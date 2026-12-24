# 21 · 多模态评测：指标、分层、异常样本与置信区间

> M3 · 数据、评测与对齐　｜　必修　｜　主论文：**MMBench: Is Your Multi-modal Model an All-around Player?**

> **提示**：评测课不要求你刷完所有榜单；完成标准是能独立设计一个别人能复现的小评测协议。

## 先修

15 · LLaVA

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

“我的模型更强”必须落在可复现的评测协议上。多模态评测比文本评测更容易受 prompt、分辨率、选项顺序、judge 偏差和数据泄漏影响；算法岗必须能自己设计小评测集、做分桶和统计显著性。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

“我的模型更强”必须落在可复现的评测协议上。文本评测已经很难，多模态评测更容易受 prompt、分辨率、选项顺序、judge 偏差和数据泄漏影响：同一模型换一个 prompt 模板可能差几个点，换一种答案抽取规则（严格匹配还是从句子里找字母）又可能差几十个点。本课的目标是让你能独立设计一个小评测集、按类别分桶、计算置信区间、识别位置偏置和 judge 偏差，并把总分掩盖的失败找出来。MMBench 作为主论文，强调模型要“全方面”（all-around）而不是只在一类题上强，并提出用选项循环评测（circular eval）避免模型只偏爱某个选项位置。本课机制实验是一个请求聚合器：从 JSONL 读入预测，计算可回答样本的准确率、分层准确率、宏平均、bootstrap 95% 置信区间、拒答率与幻觉率，并做 circular eval、judge 严宽敏感性分析和陷阱样本对照。学完要能回答：准确率、宏平均、circular eval 分别解决什么；为什么固定 prompt 模板与分辨率；LLM-as-a-judge 的偏差从哪里来；bootstrap 区间怎么算、为什么不能只看 0.1% 的差距；如何分桶发现被总分掩盖的失败；如何检测泄漏；多模态幻觉评测与一般问答准确率有何区别。

## 2. 前置知识

需要概率统计的基本概念：随机变量、期望、分位数、重采样；会计算准确率、加权平均、宏平均。需要理解评测集划分和统计显著性：在有限样本上，准确率本身有抽样波动，不能把两个模型的小数点差异当作真实差异。还要了解多模态模型的推理输出形式：可以是选项字母、句子或带解释的文本，评测系统要把这些输出归一化后再与标准答案比较。对 LLM-as-a-judge 而言，需要知道“用一个大模型做裁判”会引入与 judge 本身相关的偏差，因此要做人工抽查和一致性分析。若对 MMBench、MMMU、MathVista、HallusionBench、POPE 等基准不熟，可先读 README 的扩展论文列表；本课不要求刷榜，只要求理解指标定义与陷阱。

## 3. 核心概念与公式

记可回答样本集合为 $A$，$n=|A|$，第 $i$ 个样本的正确性为 $y_i=1$（未拒答且预测等于标准答案）或 0（答错或拒答）。准确率是

$$
\mathrm{Acc} = \frac{1}{n}\sum_{i\in A} y_i
$$

若按类别 $c$ 分成 $C$ 桶，桶内准确率为 $\mathrm{Acc}_c$，样本数为 $n_c$，则宏平均是

$$
\mathrm{Macro} = \frac{1}{C}\sum_c \mathrm{Acc}_c
$$

宏平均与微平均（总体准确率）的区别在于：宏平均给每个类别相同权重，能防止大类主导；当陷阱样本改变了类别样本数时，总体准确率可以不变而宏平均变化。本课 300 条基础样本的类别正确数分别是 chart 90/100、ocr 60/100、reasoning 75/100；加入 20 条陷阱样本（15 条 chart 正确、5 条 ocr 错误）后，总正确数从 225/300 变成 240/320，仍为 0.75；但 chart 从 0.9000 升到 0.9130，ocr 从 0.6000 降到 0.5714，宏平均从 0.7500 降到 0.7448。这就是“总分不变但分桶变差”。

Bootstrap 置信区间：从 $n$ 个 0/1 正确性中用有放回方式重复抽样 $n$ 个，算一次准确率；重复 $B$ 次（本课 $B=1000$）得到分布，取 2.5% 与 97.5% 分位数作为 95% 区间。直觉是：如果评测集换一批同样分布的样本，准确率可能在这一区间内波动。本课点估计 0.7500，区间 $[0.7000,0.8000]$，宽度约 10 个百分点。

选项循环评测（circular eval）：一份样本的正确答案位置偏斜（例如 70% 的正确项在 B），若模型总爱选第一个位置，它也可能在原始顺序上“猜对很多”。做法是把选项循环旋转 $k=0,1,\dots,n-1$ 次，并记录模型在各旋转下的预测位置；把预测位置映射回原选项再判断对错，最后对旋转与题目取平均。本课的合成数据中正确答案位置权重为 $[0,0.7,0.2,0.1]$，模型有 0.5 概率具备解题能力、否则有 0.9 概率选第一个位置；结果普通准确率 0.4900，circular 准确率 0.6125，说明原始顺序高估了位置偏置带来的“能力”。

幻觉评测：本课用“不可回答却没有拒答”的比例作为简化幻觉率。一般问答准确率只在可回答样本上算对错，而幻觉评测关注模型面对无答案问题时是否编造。二者不能互相替代：一个模型可以答对多数可回答题，却在无答案题上大量输出看似合理的错误答案。拒答评测则要分别看全体拒答率与不可回答子集拒答率：本课全体拒答率 0.0278（10/360），不可回答子集拒答率 0.2500（10/40），后者才是“知道该拒答”的能力。

## 4. 模型结构 / 算法流程与数据流

评测流水线分两段：先由被测模型产生预测，再聚合成指标。`impl/core.py` 用合成数据模拟第一段：`make_synthetic_records` 生成 360 条主记录——300 条基础（chart/ocr/reasoning 各 100 条，正确数为 90/60/75）、40 条不可回答（其中 10 条拒答，其余 30 条给出错误选项视为幻觉）、20 条陷阱（15 条 chart 正确、5 条 ocr 错误）；`make_circular_records` 生成 200 条带 4 个旋转位置的记录。`write_jsonl`/`load_jsonl` 把记录按行写成 JSONL 再读回，模拟真实评测的存储与读取。聚合函数依次作用在记录上：`answerable_records` 取出可回答子集；`accuracy` 在同一口径下算总准确率；`per_category_accuracy` 和 `macro_average` 做分层与宏平均；`bootstrap_ci` 对可回答样本做重采样；`refusal_stats` 算全体与不可回答子集拒答率；`hallucination_rate` 算不可回答未拒答比例；`circular_eval` 计算普通与旋转后准确率；`judge_correct`/`judge_accuracy`/`judge_disagreement` 比较严格与宽松 judge；`trap_analysis` 比较移除/加入 20 条陷阱前后；`torch_accuracy` 用张量重算同一准确率做交叉校验。`run.py` 把 360+200 条记录写入临时 JSONL、读回、分 subset 后调用上述函数，打印所有指标。

## 5. 训练目标与推理流程

本课不训练模型，训练目标这一节对应的是“评测协议的设计目标”：用尽量少的假设得到可复现、可比较的结论。理想流程是：固定被测模型版本、prompt 模板、输入分辨率、答案抽取规则和随机种子；每个样本保存 id、类别、标准答案、模型原始输出、解析后的选项和是否拒答；然后用统一脚本计算指标，并同时报告总准确率、分层准确率、宏平均、置信区间与拒答/幻觉指标。推理阶段的差异要单独记录：例如同一份预测文本，严格 judge 要求文本恰好是字母，宽松 judge 从文本中抽取首个独立选项字母；结果 strict=0.2750、lenient=0.7500，分歧率 0.4750。这说明 judge 规则会把同一个模型的分数改写，报告结果时必须写明 judge 实现。若要评测真实 VLM，需要先在本地跑推理、把输出写入 JSONL，再复用同一套聚合函数，确保口径一致。

## 6. 关键设计取舍与常见误区

第一，准确率方便但不全面：它容易被大类样本主导，也不区分“不会答”和“答错”；分层与宏平均能暴露类别不平衡时的真实情况。第二，宏平均不是万能的：当某些桶样本很少时，桶内准确率方差很大，宏平均会被小桶的随机波动拉偏。第三，bootstrap 区间刻画的是评测集抽样不确定性，不包含模型训练随机性、prompt 选择和 judge 偏差；不能把它当作“模型能力”的全部误差。第四，circular eval 能检测选项位置偏置，但不能修复 prompt 写法、图像分辨率、语言或领域分布带来的偏差；它测的是特定位置偏好的稳健性。第五，LLM-as-a-judge 有位置偏好、长度偏好、自我偏好、格式敏感和拒答误判等偏差；要用人工抽查、多 judge 交叉、固定 judge prompt 与解析规则来校准，并报告分歧率。第六，数据泄漏检测不能只看文本去重：还需要图像哈希/近似去重、caption n-gram 重叠、embedding 近邻检索，以及检查评测集是否出现在训练数据源中。第七，幻觉评测与准确率评测要分开：不可回答样本的拒答能力、以及可回答样本中“答对了但理由错误”的忠实性，都需要单独设计。

## 7. 与本课机制实验的对应

`impl/core.py` 的函数群覆盖了 README 要求的全部指标：严格/宽松 judge 对应答案抽取差异，circular eval 对应位置偏置，bootstrap 对应置信区间，拒答/幻觉对应安全性与诚实性，trap_analysis 对应“总分不变但分桶变差”。`impl/run.py` 的主线是“写 JSONL $\to$ 读回 $\to$ 聚合”，并在日志中列出：main=360、answerable=320、总准确率 0.7500、宏平均 0.7448、bootstrap $[0.7000,0.8000]$、chart 0.9130/ocr 0.5714/reasoning 0.7500、拒答 0.0278、不可回答拒答 0.2500、幻觉 0.7500、严格 judge 0.2750/宽松 0.7500/分歧 0.4750、circular $0.4900\to 0.6125$、陷阱前后宏平均 $0.7500\to 0.7448$。`torch_accuracy_check=0.7500` 且与纯 Python 实现一致，验证了张量聚合没有算错。这里的“失败样例”有两层：一是 synth 数据里被故意设为不可回答却未拒答的 30 条（占不可回答 75%），二是加入陷阱后 ocr 桶从 0.6000 降到 0.5714、宏平均下降。

## 8. 自测与论文阅读提示

合上讲义回答 README 的七个问题，并手算一个 4 选项的 circular eval 例子：把“正确项在 B、模型总选 A”的两种情况分别在原始和旋转后算准确率。然后读 MMBench（arXiv:2307.06281），重点看它如何定义 circular eval、如何组织细粒度能力维度、如何避免 prompt/选项顺序带来的偏差；再选读 MMMU、MathVista、HallusionBench、POPE 中的一两篇，理解不同能力与幻觉的评测方式。建议自测时能解释：为什么固定 prompt 模板与相同分辨率；为什么用 bootstrap 而不是只看一个点；为什么 LLM-as-a-judge 需要校准；如何按题型/分辨率/语言/图像类型分桶；如何用图像哈希与 n-gram 检测泄漏；为什么幻觉率与准确率不同。

## 原始论文

- **标题**：MMBench: Is Your Multi-modal Model an All-around Player?
- **作者**：Yuan Liu 等（OpenCompass / 上海 AI Lab）
- **发表**：ECCV 2024（2024）
- **arXiv**：[abs/2307.06281](https://arxiv.org/abs/2307.06281)
- **PDF**：[arxiv.org/pdf/2307.06281](https://arxiv.org/pdf/2307.06281)

## 扩展论文

- [MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark (2311.16502)](https://arxiv.org/abs/2311.16502)
- [MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts (2310.02255)](https://arxiv.org/abs/2310.02255)
- [HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion (2310.14566)](https://arxiv.org/abs/2310.14566)
- [Evaluating Object Hallucination in Large Vision-Language Models (2305.10355)](https://arxiv.org/abs/2305.10355)
- [Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis (2405.21075)](https://arxiv.org/abs/2405.21075)
- [LongVideoBench: A Benchmark for Long-context Interleaved Video-Language Understanding (2406.16858)](https://arxiv.org/abs/2406.16858)

## 官方资源

- [MMBench 官方仓库](https://github.com/open-compass/MMBench)
- [VLMEvalKit（多模态评测工具）](https://github.com/open-compass/VLMEvalKit)
- [MMMU 官方仓库](https://github.com/MMMU-Benchmark/MMMU)
- [HallusionBench 官方仓库](https://github.com/tianyi-lab/HallusionBench)

## 学习仓库与补充资料

- [LMMs-Eval](https://github.com/lmms-lab/LMMs-Eval)
- [OpenCompass](https://github.com/open-compass/opencompass)
- [论文阅读与评测笔记：POPE](https://github.com/AoiDragon/POPE)

## 读完要能回答

1. 准确率、宏平均、选项循环评测（circular eval）分别解决什么问题？
2. 为什么需要用固定 prompt 模板和相同分辨率做公平比较？
3. LLM-as-a-judge 的偏差从哪里来？怎样校准和抽查？
4. 自助法 bootstrap 置信区间怎么计算？为什么不能只看 0.1% 的小数点提升？
5. 怎样按题型/分辨率/语言/图像类型分桶，发现总体分数掩盖的失败？
6. 数据泄漏、评测集污染和训练数据重叠怎样检测？
7. 多模态幻觉评测与一般问答准确率的区别是什么？

## 机制实验（本地可跑）

实现评测结果聚合器：读取 JSONL 预测，计算 per-category 准确率、宏平均、bootstrap 95% CI、拒答率和幻觉率；对同一份模型输出做 circular eval 和对不同 judge prompt 的敏感性分析。用含 20 条陷阱样本的本地小评测集演示“总分不变但分桶变差”。

## 真实任务（作品集）

选一个 2B-7B VLM，在 MMBench-MMMU-MathVista-HallusionBench 中选两个基准各抽 50-100 条，用统一 prompt 评测；保存原始输出、分层指标、置信区间、10 个失败样例和 p95 延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：20 · 多模态数据工程：过滤、去重、配比与许可](../20-multimodal-data/README.md) · [下一站：22 · 多模态对齐与偏好优化：RLHF、DPO、GRPO →](../22-multimodal-alignment/README.md)
