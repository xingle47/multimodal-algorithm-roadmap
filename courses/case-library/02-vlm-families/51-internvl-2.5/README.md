# 51 · InternVL 2.5

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling**

## 先修

无

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [原始论文详解](paper/README.md)

## 为什么读它

InternVL 2.5 把改进拆成 model、data 和 test-time scaling 三条线，并推出多尺寸模型，便于做对照实验。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

InternVL 2.5 的主线是把性能提升拆成 model scaling、data scaling、test-time scaling 三条线，并引入 MPO（Multimodal Preference Optimization）训练。它要回答：如何组合更大的模型与更高质量的图文数据？如何让模型学会“在多个候选中选更好的回答”，而不只是拟合标准答案？测试时多采样、重排或投票如何提升可靠性？课程让你能解释这三种 scaling 分别指什么，MPO 解决什么问题，多尺寸模型如何帮助部署，以及为什么数据质量比单纯堆量更重要。

机制实验不复现生成式大模型，而是把 MPO 的偏好思想压缩成一个图文打分器：每张图配一个正确类文本和一个错误类文本，训练模型让正确文本得分高于错误文本。

## 2. 前置知识

余弦相似度、sigmoid 与 log-sigmoid；二分类/排序思想；交叉熵；文本嵌入与字符级 token；padding mask 与 masked mean pooling；对比学习；强化学习/偏好优化中的“chosen/rejected”对。定义上，余弦相似度 $\cos(u,v)=u\cdot v/(\|u\|\cdot\|v\|)$ 只看方向；$\mathrm{sigmoid}(z)=1/(1+e^{-z})$，$\log\sigma(z)$ 是把“分数差”变成概率对数。偏好训练的目标是最大化正确候选相对错误候选的胜率。

## 3. 核心概念与公式

图像编码器输出 $v\in\mathbb{R}^D$，文本编码器输出 $t\in\mathbb{R}^D$（本课 $D=64$）。打分 $s=\cos(v,t)$。对同一张图，记正确文本得分为 $s^+$，错误文本得分为 $s^-$，$\beta$ 为温度系数，损失为 $L=-\log\sigma(\beta(s^+-s^-))=\log(1+\exp(-\beta(s^+-s^-)))$。当 $s^+-s^-$ 为正且越大，loss 越小；为负时损失迅速增大。$\beta$ 控制“惩罚的陡峭程度”：越大，对负间隔的惩罚越强、梯度越尖锐；越小，目标越平缓。实现中 mpo_loss 对 batch 取平均。

文本表示用字符级 embedding：token_ids 形状 $(B,L)$，embedding 后 $(B,L,D)$；mask 形状 $(B,L)$，masked mean 为 $t=\sum_i m_i\cdot e_i/\sum_i m_i$，形状 $(B,D)$，再经过两层 MLP（中间 GELU）。图像经三层卷积和全局平均池化得到 $(B,D)$。

评估用“10 类匹配排名准确率”：把每张测试图与 10 个类别 prompt 都计算 cosine，取最高分对应的类别，与真实标签比较。它衡量的是相对排序能力，不是生成答案的准确率。

## 4. 模型结构 / 算法流程与数据流

`core.py` 中：ImageEncoder 用 $\mathrm{Conv2d}(3,32,\mathrm{s2})\to\mathrm{BN}\to\mathrm{ReLU}\to\mathrm{Conv2d}(32,64,\mathrm{s2})\to\mathrm{BN}\to\mathrm{ReLU}\to\mathrm{Conv2d}(64,D)\to\mathrm{ReLU}\to\mathrm{AdaptiveAvgPool2d}(1,1)$ $\to$ flatten，输出 $(B,D)$。TextEncoder 用 $\mathrm{embedding}(\mathrm{vocab},D)+\text{masked mean}+\mathrm{Linear}(D,D)\to\mathrm{GELU}\to\mathrm{Linear}(D,D)$。MiniMPO.score 返回 $(B,)$ 余弦分数，供损失和排名使用。

`run.py` 的 make_text_batch 把 10 条 prompt（格式 “a photo of a {class}”）按字符构建词表并 padding，得到 prompt_ids/prompt_mask。训练每步随机抽 32 张图，chosen 为真实类别 prompt，rejected 为随机非同类 prompt（标签加随机非零偏移后取模）；分别算 chosen_scores 和 rejected_scores，再优化 mpo_loss。评估时把图像 repeat_interleave 10 次、prompt repeat $B$ 次，score 后 $\mathrm{view}(B,10)$，argmax 得预测类别。

真实 InternVL 2.5 的 MPO 作用在模型生成的回答上，配合参考模型/偏好数据等；本课没有 reference model、没有生成式 LLM、也没有实现 test-time scaling，只用余弦打分和类别 prompt 保留“相对偏好”的核心目标。

## 5. 训练目标与推理流程

本课用 AdamW，lr=2e-3，weight_decay=1e-4，batch=32，500 steps，$\beta=10.0$；模型 66,176 参数。运行结果：step=0000 时 ranking_acc=0.0957（接近 10 类随机猜测的 10%），step=500 时 0.3594，耗时 3.67s；中间 loss 在 0.39–0.62 间波动。它说明偏好损失确实把 10 类匹配能力从随机水平拉了上来，但模型小、文本编码器简单、步数少，不能代表大模型 MPO 的效果。

在真实生成式 VLM 里，训练通常是把“chosen 回答”和“rejected 回答”构造为序列，用它们在该模型下的对数概率差构造偏好损失（类似 DPO/偏好优化），必要时加参考模型约束；推理则给定图像和问题生成回答。测试时缩放（test-time scaling）指推理阶段多采样、自一致性/投票、重排或验证器筛选，用额外计算换取更可靠的答案。它不改变模型参数，但会增加延迟与调用成本，需要设置预算。

## 6. 关键设计取舍与常见误区

第一，分类和偏好不是一回事。分类只要求给固定类别打分；偏好要求对两个候选排序。偏好数据可以是人类偏好、奖励模型分数、或规则/验证器构造的 chosen/rejected 对。本课把“正确类文本 vs 随机错误类文本”当作偏好对，任务被大幅简化，随机负类通常很容易区分。

第二，负样本质量决定收益。随机错误类别可能明显不相关，模型容易学会；若 rejected 换成模型真实误解或高相似度错误答案，训练会更难也更有用。数据质量/难度直接影响偏好优化收益，这也是 data scaling 强调“质量”的原因。

第三，$\beta$ 不是越大越好。$\beta$ 过大时，梯度对未达标样本很尖锐，训练可能不稳定；过小时，间隔不足的样本惩罚弱，偏好区分力上不去。需要结合学习率、损失定义（是否除以 batch、是否有 reference）调参。

第四，test-time scaling 与训练不是替代关系。它用推理算力换质量，若基础模型/数据不够强，投票也无法弥补；并且多采样会显著增加延迟和显存。

第五，不要把本课的 35.94% 当成 InternVL 2.5 的指标，也不要把 MPO 等同于“只学格式”。真正的多模态偏好优化需要高质量候选和可靠的评判信号；本课只做 10 类匹配排名，没有开放域生成。

## 7. 与本课机制实验的对应

函数对应：ImageEncoder、TextEncoder 分别得到图像/文本向量；MiniMPO.score 计算余弦；mpo_loss 实现 $-\mathrm{logsigmoid}(\beta\cdot(\text{chosen}-\text{rejected}))$；`run.py` 的 make_text_batch、ranking_accuracy、main 完成文本构造、训练和评估。数据流形状：图像 $(B,3,32,32)$ $\to$ $(B,64)$，文本 $(B,L)$ $\to$ $(B,64)$，分数 $(B,)$，排名时 $(B,10)$。

结果（本地 results.md）：params=66,176；初始 ranking_acc=0.0957，最终 0.3594；500 steps、$\beta=10.0$、3.67s。可做消融：$\beta$ 取 1/5/10/20，比较收敛与稳定性；把 rejected 换成高相似度类别或模型自身错例；对比用交叉熵直接训练 10 类分类器与用偏好损失训练的差异。

## 8. 自测与论文阅读提示

自测：1）MPO 与交叉熵分类的目标差异是什么？2）为什么 chosen 与 rejected 的分数差越大 loss 越小？3）$\beta$ 过大或过小会怎样？4）rejected 换成模型真实错误回答会有什么不同？5）test-time scaling 如何提升 VLM 的可靠性？6）数据质量为何影响偏好优化？

阅读论文时，先看 model scaling、data scaling、test-time scaling 的划分与各自含义；再看 MPO 的数据构造、损失与训练细节；留意多尺寸模型（不同参数量）的对照与部署取舍；最后看评测与局限。论文中的具体数值请回到原文核对，本课不转述未核实指标。论文页面：https://arxiv.org/abs/2412.05271

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling
- 作者：Zhe Chen 等（InternVL Team）
- 发表：arXiv preprint / 技术报告（2024）
- arXiv：<https://arxiv.org/abs/2412.05271>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

2024 年底，开源多模态模型在基准上快速逼近 GPT-4o、Claude 3.5 Sonnet，但与顶尖闭源模型的差距仍存在于多学科推理、文档、图表、视频和真实世界理解。InternVL 2.5 沿用 2.0 的架构，问题不是重新设计模块，而是系统回答三个可扩展性问题：模型规模（视觉编码器从 300M 到 6B、语言模型从 1B 到 72B）如何影响性能？数据规模与数据质量如何权衡？推理时能否用更多计算提升困难任务？作者还希望验证开源模型能否在 MMMU 等推理基准上首次超过 70%。论文因此围绕 model scaling、data scaling 和 test-time scaling 三条线展开，并配合训练策略改进与数据清洗，回答“哪条 Scale 最有效、如何在开源条件下复现”。

### 2. 核心贡献

第一，发布 InternVL 2.5 系列，覆盖 1B、2B、4B、8B、26B、38B、78B 等尺寸，保持 2.0 的模型结构，在训练、测试策略和数据质量上做增强。第二，给出系统的缩放研究：比较视觉编码器大小（约 300M 与 6B）、语言模型大小、数据量以及测试时配置对结果的影响。第三，改进训练与数据：引入随机 JPEG 压缩（质量 75 到 100）、损失重加权（以长度的平方根折中 token 平均与样本平均）、数据打包，以及基于 LLM 质量打分和规则过滤的清洗流程，去除重复生成等异常样本，改善 CoT 推理。第四，测试时缩放：使用思维链提示与多数投票，在困难多模态问答上获得提升；论文称 InternVL 2.5 是首个在 MMMU 上超过 70 的开源模型，CoT 带来约 3.7 分的增益。第五，相邻的 InternVL2.5-MPO 工作把混合偏好优化用于 2.5，在各尺度上平均提升约 2 分，构成独立的后训练扩展。

### 3. 方法与结构

结构沿用 ViT-MLP-LLM：视觉编码器在 1B 到 8B 模型用 InternViT-300M，在 26B 及以上用 InternViT-6B；视觉编码器后是 MLP 投影，再是语言模型（Qwen2.5 与 InternLM2.5 系列）。输入图像经动态切块、InternViT 编码和 Pixel Unshuffle，把视觉 token 减为原来的四分之一，再经 MLP 输入 LLM；支持多图和视频，按图块或帧组织。训练上有渐进缩放策略：视觉编码器先与较小的 LLM 联合训练，用较小算力获得可复用的视觉表示，再迁移到更大的 LLM，从而减少大模型阶段所需的数据和计算。数据组织上，清洗流程对图文对做 LLM 质量打分与规则过滤，去掉异常样本；随机 JPEG 压缩模拟网络图像质量退化；数据打包把短样本拼成长序列，同时处理位置索引与注意力掩码。损失重加权可写成

$$ \mathcal{L} = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{\sqrt{n_i}}\sum_{t=1}^{n_i}\ell_{i,t}, $$

其中 $n_i$ 是第 $i$ 个回答的 token 数，$\ell_{i,t}$ 是第 $t$ 个 token 的负对数似然。这样每个样本的总权重与 $\sqrt{n_i}$ 成正比，既不像 token 平均那样让长回答主导梯度，也不像样本平均那样过分偏向短回答。测试时缩放的机制是：先用思维链提示让模型先输出推理再给答案，然后对同一问题采样多次，对最终答案做多数投票：

$$ \hat{y} = \arg\max_{c}\sum_{k=1}^{K}\mathbf{1}[\hat{y}_k = c]. $$

对选择题这类答案可枚举的任务，多数投票能利用多个样本的独立性降低方差；对开放题它不能直接套用，需要奖励模型或人工规则。论文还报告，CoT 与多数投票可以叠加使用，在困难基准上进一步提升。需要注意，本文的主体是模型、数据与测试时配置的系统性探索，而不是新模块；MPO 属于相邻的 2.5-MPO 报告（偏好 losses 与约 3M 的 MMPR 数据），不是本报告主实验的一部分。

### 4. 数据、训练与实验设置

官方模型卡给出了 2.5 的训练阶段：Stage-1 只训练 MLP 投影层，数据是用于预训练的混合语料，包括 caption、通用 VQA、科学、信息图、图表、数学、知识、OCR、文档、grounding 和对话；Stage-1.5 可选，使用同一语料并解冻视觉编码器，以增强 ViT 在稀有领域（如多语言 OCR、数学图表）上的特征提取；Stage-2 训练 ViT、MLP 和 LLM 全部模块，数据是约 16M 条高质量样本，并混入大量纯文本数据以保持纯语言能力。这些阶段以 NTP 损失优化，SFT 数据采用结构化 ChatML 样式。动态分辨率训练时最多 36 个 $448 \times 448$ tile，测试时最多 128 个。模型规模方面，1B 到 8B 使用 300M 视觉编码器，26B 到 78B 使用 6B 视觉编码器；语言模型则混合 InternLM2.5 与 Qwen2.5 系列。数据策略上，论文把 2.0 到 2.5 的数据量翻倍，同时严格过滤异常样本，并加入随机 JPEG 压缩、数据打包与损失重加权。评测覆盖面很广：多学科推理（MMMU、MMMU-Pro、MathVista、MathVision、MathVerse、OlympiadBench）、OCR 与文档（AI2D、ChartQA、TextVQA、DocVQA、InfoVQA、OCRBench、SEED-2 Plus、CharXiv）、多图与真实场景（BLINK、Mantis、MMIU、MuirBench、MMT、RealWorldQA、MME-RW、WildVision、R-Bench）、综合与幻觉（MME、MMBench、MMVet、MMStar、HallBench、MMHal、CRPE、POPE）、视觉定位（RefCOCO）、多语言（MMMB、MTVQA）、视频（Video-MME、MVBench、MMBench-Video、MLVU、LongVideoBench、CG-Bench）以及纯语言任务。对比对象包括 GPT-4o、Claude 3.5 Sonnet、Gemini 1.5 Pro 和 Qwen2-VL-72B 等。

### 5. 主要结果与证据

最受关注的证据是 MMMU：InternVL 2.5 是首个在 MMMU 上超过 70 的开源模型，78B 在验证集达到 70.1、测试集 61.8；论文把 CoT 带来的约 3.7 分提升作为推理型测试时缩放的证据，并指出多数投票还能叠加增益。按官方表格，78B 在 DocVQA 为 95.1、ChartQA 为 88.3、MathVista 为 72.3、OCRBench 为 854、MMBench 英文为 88.3，在 8B 上 MMMU 达到 56.0、DocVQA 达到 93.0，说明同一配方可以跨尺寸迁移。三条缩放线的证据各有侧重：模型缩放方面，使用 6B 视觉编码器的 78B 在官方总结中用约十分之一的训练 token 就取得了优于配 600M 视觉编码器的 Qwen2-VL-72B 的表现，作者据此强调“大视觉编码器可降低对海量数据的依赖”；此外 300M 视觉编码器在 1B 到 8B 上仍能保持可用的通用能力。数据缩放方面，2.0 到 2.5 的数据量翻倍，但更关键的是严格过滤异常样本、提升数据质量，作者发现这让 MMMU、OlympiadBench 等 CoT 推理任务明显受益；此前多数开源模型使用 CoT 反而退化。测试时缩放方面，CoT 在困难任务上有效，多数投票对可枚举答案有效，二者叠加可以进一步提高。训练增强的代价和收益也被讨论：随机 JPEG 压缩提升对真实网络图像的鲁棒性，平方根损失重加权避免注意力偏向某一长度的回答，数据打包提高训练吞吐。相邻的 2.5-MPO 报告则显示，在同一系列上加入偏好优化后，各尺度模型在 OpenCompass 上平均提升约 2 分，说明在 SFT 之后还有后训练空间。

### 6. 局限与影响

局限方面：第一，2.5 沿用 2.0 架构，没有在视觉编码器与语言模型的联合预训练方式上做根本改变，视觉模块仍是在已有文本 LLM 基础上后接；这正是后续 InternVL3 提出原生多模态预训练要回应的问题。第二，模型尺寸从 1B 到 78B，缩放研究同时牵涉视觉编码器、LLM 和数据变化，很难完全隔离单一变量；公式化的“scaling 趋势”也有评测和训练预算差异的混杂。第三，CoT 的收益依赖提示格式、模型规模和题目类型，开放性问题未必受益；多数投票假设答案可枚举，需要多次采样，推理成本线性增加；若题目有歧义或模型系统性错误，投票可能放大一致错误。第四，数据质量过滤依赖 LLM 打分与规则，会引入过滤偏差、语言和领域偏向；网络数据的版权、隐私与基准污染风险仍然存在。第五，长上下文、复杂视频、多语言和幻觉问题并未解决，78B 的部署成本也很高；评测覆盖虽广，但仍以公开基准为主。第六，MPO 在本文中只是相邻工作，主报告不包含该阶段的训练与消融。影响方面，2.5 把“模型缩放、数据质量、测试时缩放”作为开源 VLM 提升的三条基本杠杆，展示了 6B 视觉编码器的可复用性，并把 CoT 加多数投票变为实用的推理时策略；其数据过滤、打包、JPEG 增强和损失重加权等配方被后续模型广泛借鉴。它也成为 InternVL3 的直接对照：3 系列在 MMMU、数学和 OCR 综合上继续提升，并转向原生多模态预训练；2.5-MPO 与 MMPR 则推动了多模态偏好数据的公开化。

### 7. 阅读路线与思考题

建议先读摘要与引言，明确 model scaling、data scaling、test-time scaling 三条主线；再读训练与数据策略部分，关注渐进缩放、过滤流程、JPEG 增强、损失重加权和数据打包；随后读评测设置与主表，最后看测试时缩放的实验与 MPO 相邻工作。思考题：(1) 三条缩放线各自的证据是什么？哪条最依赖数据、哪条最依赖推理算力？(2) 为什么一个更大的视觉编码器能减少对训练数据的需求？这对外观与参数的交互意味着什么？(3) 随机 JPEG 压缩为什么能改善真实场景表现？它会牺牲哪些能力？(4) 平方根损失重加权与 token 平均、样本平均相比，梯度偏向有何不同？(5) CoT 为什么能提升困难题，却可能伤害简单题？多数投票在什么条件下有效、什么条件下会放大错误？(6) 2.5-MPO 是独立报告，它的偏好数据从哪里来？如果把它并入 2.5 训练流程，会改变哪些结论？(7) 相比 2.5，InternVL3 的“原生多模态预训练”试图解决本文的什么局限？

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL2.5-8B）](https://huggingface.co/OpenGVLab/InternVL2_5-8B)

## 学习仓库与补充资料

- [InternVL 官方 README 与模型列表](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. Model scaling、data scaling 和 test-time scaling 分别指什么？
2. MPO（Multimodal Preference Optimization）解决什么问题？
3. 多尺寸模型如何帮助选择部署方案？
4. 为什么说数据质量比单纯增加数据量更重要？
5. InternVL 2.5 的性能提升来自哪些部分？

## 机制实验（本地可跑）

在 5090 上跑 InternVL2_5-8B，做一个 100 条的 OCR/图表评测；如果资源允许，对比 original 与 MPO 版本，记录准确率与输出风格差异。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：50 · InternVL 1.5](../50-internvl-1.5/README.md) · [下一站：52 · InternVL3 →](../52-internvl3/README.md)
