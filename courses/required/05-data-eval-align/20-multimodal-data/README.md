# 20 · 多模态数据工程：过滤、去重、配比与许可

> M3 · 数据、评测与对齐　｜　必修　｜　主论文：**DataComp: In search of the next generation of multimodal datasets**

> **提示**：数据课程的成功标准不是“洗得越多越好”，而是每个过滤步骤都能解释它保留/删除了什么。

## 先修

09 · CLIP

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

多模态模型的能力差距往往来自数据：噪声 caption、重复图片、分辨率不均衡、类别失衡和评测泄漏。DataComp 把“数据筛选”变成了可比较的实验，而不是凭感觉清洗。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

多模态模型的能力差距往往不只来自模型结构，也来自数据：网页抓来的 caption 可能是噪声、图片重复、分辨率不均衡、类别失衡，甚至评测集样本混进了训练集。DataComp 这篇论文的价值在于把“数据筛选”变成了可比较的实验：固定训练配方，只改变数据过滤策略，再看下游效果。本课要理解多模态数据工程的几个核心动作：按图像尺寸和长宽比过滤、按 caption 长度过滤、用 CLIP 相似度过滤、做近似去重，以及为什么要记录数据配比和许可证。本课机制实验用合成图文对复现一条可复跑的小清洗流水线：先构造带噪声的数据，再逐步过滤、记录每步保留率，最后用同一个双塔对比模型做“无过滤 vs 过滤”的训练对照，比较检索 R@1 和域外表现。学完要能回答：为什么没有人工标注的噪声 caption 仍能用于 CLIP 训练、噪声上限在哪里；各种过滤分别删掉了什么；去重为何能减少评测泄漏却可能伤害长尾；DataComp 如何保证公平比较；数据配比为何影响 OCR、图表、知识和自然图像的能力平衡；如何为小项目设计数据划分与许可证记录。

## 2. 前置知识

需要理解 CLIP 的图文对比学习：图像和文本分别经双塔编码成向量，用余弦相似度判断是否匹配，训练时 batch 内一对图文互为正样本、其余为负样本。还要知道 InfoNCE 损失、softmax、交叉熵、向量归一化和 temperature 的作用。需要会读 PyTorch 的 `Linear`、`normalize`、`matmul`，理解 Python 的集合去重、`bincount`、阈值过滤。数据工程常识也很重要：训练集/验证集/测试集划分、数据泄漏、类别分布、许可证和数据集卡片。如果对 CLIP score 的来源不熟，可回看 09 课；本课不做 CLIP 预训练，而是用合成特征模拟“图像/文本向量”，以便把注意力集中在数据选择上。

## 3. 核心概念与公式

记一个样本为 $(I,T)$，编码器得到单位向量 $i\in\mathbb{R}^d$、$t\in\mathbb{R}^d$。伪 CLIP 分数（真实系统中由 CLIP 计算）定义为余弦相似度：

$$
s = \frac{i^\top t}{\|i\|\,\|t\|} \in [-1,1]
$$

本课的 `pseudo_clip_score` 直接用 `F.cosine_similarity`，以归一化特征的余弦值替代真实的 CLIP 分数。训练目标是对称 InfoNCE：设 batch 为 $N$，相似度矩阵 $S_{ij}=i_i^\top t_j/\tau$，$\tau$ 是温度（本课 0.07），则

$$
L = -\frac{1}{2N}\sum_i \left[ \log\frac{\exp(S_{ii})}{\sum_j \exp(S_{ij})} + \log\frac{\exp(S_{ii})}{\sum_j \exp(S_{ji})} \right]
$$

第一项是“图找文”，第二项是“文找图”。检索指标 R@1 是正确匹配在相似度排序中排第一的比例，mean_rank 是正确匹配排名的平均值（从 1 开始）。为什么噪声 caption 仍能训练？因为对比学习只需要 batch 内正样本对相对更相似；只要噪声没有把语义完全破坏，模型仍能学到粗略的图文对应。但噪声有上限：如果大部分 caption 与图像无关，正样本对与负样本对无法区分，训练就会学到噪声；因此过滤本质上是在提高“正样本对的信噪比”。

本课的清洗条件可以写成集合：尺寸要求 $w\ge 64$ 且 $h\ge 64$；长宽比要求 $\max(w/h,h/w)\le 2.5$；caption 长度要求 $6\le \mathrm{len}\le 120$；CLIP 分数要求 $s\ge 0.35$；去重则对图像特征取符号位打包成 `simhash`，同一哈希桶只保留第一个仍活跃的样本。去重的作用是删除近似重复样本，降低冗余和训练-评测泄漏；风险是把长尾概念中“看起来相似但语义不同”的样本误删。DataComp 为了保证不同过滤策略可比，用 track（固定算力档位/训练配方）与 scale（固定数据池规模档位）来约束资源；每个参与者在同一资源预算下训练相同模型、在相同评测集上比较，只替换过滤策略，因此差异更容易归因于数据选择。数据配比则是另一个维度：如果训练池里文档/OCR 图太少，模型在 OCR 上就弱；若自然图像占绝对多数，通用视觉能力会更强但专业能力被牺牲。

## 4. 模型结构 / 算法流程与数据流

合成数据生成（`make_synthetic_pairs`）：先生成 8 个 24 维单位类别中心；每个样本有类别标签和独有内容信号，图像与文本都由“$0.5\times$ 类别中心 + 内容信号 + 噪声”构成，因此同类别样本有共享语义、也有个体差异。注入的噪声包括：35% 样本类别失配（文本换成另一个类别的内容）、6% 宽度过小、6% 极端长宽比、4% caption 过短、4% 过长；再复制 200 对加微小扰动的近似重复样本，总数为 2200。清洗流水线 `filter_pipeline` 依次计算并累积掩码，每一步都记录 kept 与 rate：size 之后保留 2067（0.9395），aspect 后 1888（0.8582），caption 后 1723（0.7832），clip 后 1000（0.4545），dedup 后 909（0.4132）。可以看到伪 CLIP 阈值删得最多，去重再删掉约 9%。双塔 `DualEncoder` 把 24 维输入经 `Linear(24,64)→GELU→Linear(64,24)` 投影，再 L2 归一化到单位球；`info_nce_loss` 在 $(B,B)$ 相似度矩阵上计算对称损失；`train_dual_encoder` 固定初始化与 200 步、batch=256、lr=1e-3。评测用 `make_eval_pairs` 生成同分布干净对（噪声 0.12）和域外对（噪声 0.20），再用 `retrieval_r1` 算 R@1 与 mean_rank。

## 5. 训练目标与推理流程

清洗本身没有训练目标，它是一个按规则累积布尔掩码的过程；真正训练发生在双塔的 InfoNCE 上。推理/评测时把图像和文本编码为单位向量，计算 $N\times N$ 相似度矩阵，取每行最大值索引与对角标签比较，得到 R@1 和正确排名。results.md 显示：无过滤训练 pool=2200，末步 loss=3.0024，同分布 R@1=0.8457、mean_rank=1.35、域外 R@1=0.2852；过滤后 pool=909，末步 loss=0.5256、R@1=0.9082、mean_rank=1.20、域外 R@1=0.3223。过滤后 loss 大幅下降、检索提升、域外表现也更好，方向符合“去掉失配 caption 和重复样本能提高信噪比”的预期。但要注意：这是合成特征和小模型，参数量仅 6,320，R@1 高不代表真实 CLIP 的效果；真实数据中过滤阈值会引入分布偏移，域外 performance 可能下降。推理流程还包含数据划分：训练用 2200 或 909 条，评测用独立的 512 条干净对；不能把评测对混进训练池，否则 R@1 会虚高。

## 6. 关键设计取舍与常见误区

第一，过滤不是“越多越好”：CLIP 阈值高会删掉大量难样本，可能让训练集过于简单，模型在困难样例上变差；阈值太低又保留了失配 caption。第二，去重能减少评测泄漏和冗余，但会删掉长尾概念的近似样本；语义去重（如 SemDeDup）比像素/哈希去重更可能保留语义差异，但成本更高。第三，尺寸与长宽比过滤可能系统性删除手机竖图、长截图或细长文档，影响下游场景覆盖；要按任务决定阈值。第四，caption 长度过滤会删掉很短但有信息量的标签，也会删掉很长但包含细节的描述；不能只看长度。第五，DataComp 式的公平比较依赖固定训练配方与评测协议；如果不同组用不同 backbone、不同训练步数，就无法比较过滤策略。第六，数据配比是能力平衡问题：通用图像、OCR/文档、图表、知识类数据各有价值，比例需要按目标场景实验决定。第七，许可证与数据卡是数据工程的一部分：要记录来源、许可、过滤规则、已知偏差，避免不可用数据进入训练或发布。第八，合成数据的噪声是“受控”的，真实网页数据的噪声结构更复杂，不能把 toy 保留率当成真实数据的经验。

## 7. 与本课机制实验的对应

`impl/core.py` 中的函数与数据流一一对应：`make_class_centers`、`make_synthetic_pairs` 构造带尺寸/长宽比/长度/失配/重复的合成对；`pseudo_clip_score` 用余弦相似度替代 CLIP；`simhash` 与 `near_duplicate_mask` 做近似去重；`filter_pipeline` 依次执行五步并返回每步统计；`DualEncoder`、`info_nce_loss`、`train_dual_encoder` 完成对比训练；`make_eval_pairs` 与 `retrieval_r1` 完成同分布与域外评测。`impl/run.py` 用 seed=0 固定数据与初始化，分别训练无过滤和过滤两个模型，打印保留率、loss、R@1、mean_rank 和域外 R@1。`impl/results.md` 的实际输出与上面引用的数字一致。最值得保存的失败样例是：去重步骤把 1000 条删到 909 条，其中有些“近似重复”可能是同一语义类别的不同个体；另外，域外 R@1 仍只有 0.3223，说明过滤并不能消除分布偏移。实验的局限也已写明：合成数据、简化网络、无真实 CLIP、无真实图像，不能当作论文复现或 SOTA。

## 8. 自测与论文阅读提示

合上讲义回答 README 的六个问题，重点想清楚：噪声 caption 为什么还能训练、噪声何时会伤害训练；CLIP score、image quality、caption quality、去重各自过滤什么；去重为何减少泄漏又会伤害长尾；DataComp 的 track/scale 怎样控制变量；数据配比如何影响 OCR、图表、知识和自然图像的平衡；小项目的 train/val/test 与许可证记录怎么做。然后读 DataComp（arXiv:2304.14108），重点看它如何固定训练配方、比较不同过滤策略、以及 filter 的设计空间；扩展阅读可看 LAION-5B、Data Filtering Networks、SemDeDup。也可以对照本课 `impl/README.md` 的“真实任务”：从公开子集抽 10k 条，做语义去重和 CLIP 过滤，用相同预算训练小 CLIP，比较 R@1、mean rank 与类别覆盖率，并写出数据卡（来源、许可、过滤规则、已知偏差）。自测时能解释为什么本课的过滤后 R@1 提升不代表真实数据一定提升，并说明如何设计一个能检验“去重伤害长尾”的对照实验。

## 原始论文

- **标题**：DataComp: In search of the next generation of multimodal datasets
- **作者**：Samir Yitzhak Gadre 等（DataComp 团队）
- **发表**：NeurIPS 2023 Datasets and Benchmarks（2023）
- **arXiv**：[abs/2304.14108](https://arxiv.org/abs/2304.14108)
- **PDF**：[arxiv.org/pdf/2304.14108](https://arxiv.org/pdf/2304.14108)

## 扩展论文

- [LAION-5B: An open large-scale dataset for training next generation image-text models (2210.08402)](https://arxiv.org/abs/2210.08402)
- [Conceptual 12M: Pushing Web-Scale Image-Text Pre-Training To Recognize Long-Tail Visual Concepts (2102.07159)](https://arxiv.org/abs/2102.07159)
- [Data Filtering Networks (2309.17425)](https://arxiv.org/abs/2309.17425)
- [SemDeDup: Data-efficient learning at web-scale through semantic deduplication (2210.00939)](https://arxiv.org/abs/2210.00939)
- [Deduplicating Training Data Makes Language Models Better (2107.06499)](https://arxiv.org/abs/2107.06499)

## 官方资源

- [DataComp 官方仓库](https://github.com/mlfoundations/datacomp)
- [DataComp 排行榜](https://www.datacomp.ai/)

## 学习仓库与补充资料

- [OpenCLIP（CLIP 评分与训练参考）](https://github.com/mlfoundations/open_clip)
- [LAION-5B 数据集](https://laion.ai/blog/laion-5b/)
- [Data Filtering Networks](https://github.com/facebookresearch/DataFilteringNetworks)

## 读完要能回答

1. 为什么没有人工标注的 noise caption 仍然能用于 CLIP 训练？噪声的上限在哪里？
2. CLIP score、image quality、caption quality、去重分别过滤掉了什么类型的样本？
3. 为什么去重会减少评测集泄漏，但也可能伤害长尾概念？
4. DataComp 的 track/scale 如何保证不同过滤策略的比较公平？
5. 多模态数据配比为什么会影响 OCR、图表、知识和自然图像之间的能力平衡？
6. 如何为一个小型项目设计 train/val/test 划分和许可证记录？

## 机制实验（本地可跑）

实现一个可复现的小数据清洗流水线：根据图像尺寸/长宽比、caption 长度、CLIP 相似度分布和近似重复率过滤样本；保留每一步的保留率、分布图和错误样例。用合成/现有小数据集做“无过滤 vs 过滤”的训练消融，记录检索 R@1 和域外表现。

## 真实任务（作品集）

从 LAION/CC12M 的公开子集或自己的图片-描述数据中抽 10k 条，运行语义去重+CLIP 分数过滤；用相同预算训练/微调一个小 CLIP，比较 R@1、mean rank 和类别覆盖率，写出数据卡（来源、许可、过滤规则、已知偏差）。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：19 · LLaVA-OneVision](../../04-vlm-training/19-llava-onevision/README.md) · [下一站：21 · 多模态评测：指标、分层、异常样本与置信区间 →](../21-multimodal-evaluation/README.md)
