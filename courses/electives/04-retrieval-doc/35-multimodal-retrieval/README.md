# 35 · 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用

> R · 检索与文档（选修）　｜　选修　｜　主论文：**Dense Passage Retrieval for Open-Domain Question Answering**

> **提示**：第 36 课 ColPali 是本课在文档图像上的特化；若时间有限，先做本课的 bi-encoder，再读 ColPali。

## 先修

09 · CLIP

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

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

多模态 RAG 不只是“把图片丢给 VLM”。召回质量、向量归一化、hard negative、rerank、多向量存储和引用证据决定最终答案是否可信。ColPali 是 late interaction 在文档上的一个应用，先补通用检索基础。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

多模态 RAG 的关键不只是把图片喂给 VLM，而是先召回对的证据，再让生成器基于证据回答并给出引用。召回差、向量没归一化、缺少 hard negative、rerank 缺失、多向量存储成本失控，都会让最终答案不可信。本课从 DPR 的双塔检索出发，讲清 bi-encoder、cross-encoder、late interaction 的差异，并用 toy 语料演示“检索错”和“检索对但生成错”的归因。

## 2. 前置知识

- 向量与相似度：内积、余弦相似度；L2 归一化后内积等于余弦。
- Softmax 与交叉熵：把一组分数变成概率并计算负对数似然。
- 对比学习：正例/负例、in-batch negatives、温度 $\tau$。
- 检索指标：R@K、MRR、nDCG。
- 生成器：本课用主题分类器 ToyReader 模拟。

## 3. 核心概念与公式

Bi-encoder：$q=f_q(x)\in\mathbb{R}^D$，$d=f_d(y)\in\mathbb{R}^D$，先各自 L2 归一化，再算 $\mathrm{sim}(q,d)=q\cdot d$。文档向量离线算好，查询时只需与全库做内积，检索成本 $O(ND)$，$N$ 为文档数。

Cross-encoder：把 $[\mathrm{query};\mathrm{doc}]$ 拼起来过 Transformer 再打分，精度通常更高，但每条候选都要前向，查询时成本是 $O(N)$ 次 Transformer，海量文档不实用。

Late interaction（ColBERT/MaxSim）：查询保留 $L_q$ 个 token 向量 $q_i$，文档保留 $L_d$ 个 token 向量 $d_j$，分数 $S(q,d)=\sum_{i=1}^{L_q}\max_{j=1}^{L_d}(q_i\cdot d_j)$。它既保留细粒度匹配，又允许文档离线编码；代价是每篇文档存 $L_d$ 个向量。

InfoNCE：给定 batch 内 $B$ 个 query 和 $B$ 个 doc，分数 $S\in\mathbb{R}^{B\times B}$，$S_{ij}=q_i\cdot d_j$。$L=-\frac{1}{B}\sum_i\log\left[\frac{\exp(S_{ii}/\tau)}{\sum_j\exp(S_{ij}/\tau)}\right]$。对角是正例，其余是 in-batch negatives；温度 $\tau$ 越小，分布越尖。hard negative 是分数接近但不匹配的候选，能教会模型区分近邻；in-batch 负例便宜，但可能混入假负例。in-batch 负例的数量随 batch 增大，batch=64 时每个 query 有 63 个负例；负例越难，梯度越集中在边界样本。若 batch 内出现同主题/近重复，假负例会把本应相近的表示推远，需去重或过滤。温度 $\tau=0.07$ 是较早的检索常用值，过大则梯度太平，过小则训练不稳。

指标：R@K 是前 $K$ 名包含正例的比例；$\mathrm{MRR}=\frac{1}{N}\sum_i\frac{1}{\mathrm{rank}_i}$；$\mathrm{nDCG}$ 用 $\mathrm{DCG@}K=\sum_i\frac{2^{\mathrm{rel}_i}-1}{\log_2(i+1)}$ 除以 $\mathrm{IDCG}$ 归一化。R@K 衡量“相关证据是否在前 $K$”，$\mathrm{MRR}$ 对第一个相关结果的位置敏感，$\mathrm{nDCG}$ 还能区分相关性等级与排序位置。实际 RAG 常同时报告 recall@k、$\mathrm{MRR}$ 和带标注的答案正确率：召回高但排序差，生成器可能仍拿不到对的证据。

## 4. 模型结构 / 算法流程与数据流

合成语料中每个文档有 $K=8$ 个块，第 0 块是唯一身份向量，第 1 块携带主题，其余随机；查询是第 0 块加噪。BiEncoder 把文档块沿块维平均池化成 $(B,D)$，再与查询一起过共享 MLP，最后 L2 归一化；这会把唯一块的信息稀释。MultiVectorEncoder 对每个块单独过共享 MLP，保留 $(B,K,D)$ 多个向量；查询视为 $(B,1,D)$。检索时：

- bi：encode_query $(B,D)$ 与 encode_doc $(B,C,D)$ 点积，得 $(B,C)$；
- multi：查询的 1 个 token 与每个文档的 $K$ 个块做 MaxSim，得 $(B,C)$。

ToyReader 接收 [query, 均值池化的检索文档] 的 2D 特征，做 5 类主题分类。

## 5. 训练目标与推理流程

train_retriever 中 kind='bi' 使用 info_nce_loss，kind='multi' 使用 maxsim 后的 info_nce_from_scores；batch=64、300 步、Adam lr=1e-3、$\tau=0.07$，每批对角为正例。ToyReader 用 label_noise=0.35 的交叉熵训练，模拟生成器读错证据。推理时 retrieval_scores 返回 $(B,C)$，rank_queries 给正例的 1-based 名次与 top1；metrics_from_ranks 输出 R@1/R@5/MRR；case_indices 筛出“检索命中但 reader 错”和“检索错”两类案例。本课结果中 bi R@1=0.125、multi R@1=1.000，但这是“唯一块被平均稀释 vs MaxSim 保留”的合成设定，不能外推成多向量普遍优于单向量。BiEncoder 的失败并非“单向量天生不能检索”，而是 mean pooling 把 8 个等权块平均，唯一身份块的信息被主题块和随机块稀释；MultiVectorEncoder 的 query 只有 1 个 token，MaxSim 会直接寻找响应最高的 identity 块。合成数据故意放大了这个差异，真实语料要同时比较文本长度、字段匹配、语义泛化与存储成本。存储上 10 万文档 fp32 单向量约 25.6MB，8 向量约 204.8MB（8 倍）。

## 6. 关键设计取舍与常见误区

单向量存储小、查询快，但平均池化会丢细节；多向量召回强，但存储与 MaxSim 计算都涨，索引和候选裁剪也更复杂；cross-encoder 适合作为 rerank，而非全库召回。常见误区：忘了 L2 归一化导致分数尺度失控；把 batch 内所有非对角都当可靠负例（重复/近重复文档会造成假负例）；只报 R@1 不报 R@K、MRR 和延迟；忽略多向量存储成本；把检索器指标与生成器指标混在一起。RAG 还应设计引用、证据不足拒答和失败归因：先看有没有看到证据（检索），再看给对证据后生成器能否答对（生成）。本课用 ToyReader 的 RIGHT_GEN_WRONG 与 RETRIEVAL_WRONG 两类案例做这件事。更细的诊断是三个条件概率：gold evidence 是否在 top-k（召回）；给了 gold evidence 时 reader 是否答对（生成能力）；给了实际检索结果时 reader 是否答对（端到端）。若仅第三项差，问题可能在排序、上下文拼接或生成器忽略证据，而不是召回。

## 7. 与本课机制实验的对应

core.py 的关键函数：l2_normalize、info_nce_from_scores、info_nce_loss、maxsim_matrix、make_chunk_corpus、BiEncoder、MultiVectorEncoder、ToyReader、train_retriever、train_reader、retrieval_scores、rank_queries、metrics_from_ranks、case_indices、storage_mb、total_params。形状：训练 query=$(384,64)$、docs=$(384,8,64)$，评测 query=$(128,64)$、docs=$(128,8,64)$。bi/multi 的 R@1、存储比、查询噪声鲁棒性（$\sigma=0.05$ 与 $0.5$）都在 run.py 中固定种子可复现。可做消融：去掉归一化、把 in-batch 换成随机负例、改变 chunk 数、比较 MaxSim 与 pooled 单向量。

## 8. 自测与论文阅读提示

回答：bi/cross/late 的成本与效果差异；in-batch、hard negative、蒸馏各做什么；R@K/MRR/nDCG 衡量什么；多向量存储怎么估算；RAG 引用与拒答怎么设计；如何定位召回还是生成问题。读 DPR（arXiv:2004.04906）时关注双塔与负例采样；读 ColBERT/ColBERTv2（2004.12832、2112.01488）时关注 MaxSim 与压缩；读 RAG（2005.11401）时关注生成器如何融合检索证据；第 36 课把 late interaction 用到文档页图像。

## 原始论文

- **标题**：Dense Passage Retrieval for Open-Domain Question Answering
- **作者**：Vladimir Karpukhin 等
- **发表**：EMNLP 2020（2020）
- **arXiv**：[abs/2004.04906](https://arxiv.org/abs/2004.04906)
- **PDF**：[arxiv.org/pdf/2004.04906](https://arxiv.org/pdf/2004.04906)

## 扩展论文

- [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT (2004.12832)](https://arxiv.org/abs/2004.12832)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (2005.11401)](https://arxiv.org/abs/2005.11401)
- [ColPali: Efficient Document Retrieval with Vision Language Models (2407.01449)](https://arxiv.org/abs/2407.01449)
- [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction (2112.01488)](https://arxiv.org/abs/2112.01488)

## 官方资源

- [Dense Passage Retrieval 官方仓库](https://github.com/facebookresearch/DPR)
- [ColBERT 官方仓库](https://github.com/stanford-futuredata/ColBERT)

## 学习仓库与补充资料

- [Sentence Transformers](https://github.com/UKPLab/sentence-transformers)
- [BEIR 检索评测](https://github.com/beir-cellar/beir)
- [ColPali（本仓库第 36 课）](../36-colpali/README.md)

## 读完要能回答

1. bi-encoder、cross-encoder、late interaction 的计算成本与召回效果有什么区别？
2. in-batch negatives、hard negatives、distillation 各起什么作用？
3. R@K、MRR、nDCG 分别衡量什么？为什么 R@1 不是唯一指标？
4. 多向量检索的存储成本如何估算？延迟瓶颈在检索还是 VLM 生成？
5. RAG 的引用、拒答和证据不足判断怎样设计？
6. 当检索器与生成器都错误时，怎样定位是召回问题还是生成问题？

## 机制实验（本地可跑）

从零实现 bi-encoder 对比检索：L2 normalize、温度、in-batch negatives、InfoNCE；再实现一个简化 MaxSim，比较单向量与多向量检索在合成/小文档集上的 R@1、MRR 和存储成本。构造一个“检索对了但生成错”和“检索错了”的案例各 3 个。

## 真实任务（作品集）

用 CLIP/SigLIP 对 500-2000 张图片建索引，做图文检索和带引用的 VLM 问答；对检索结果重排、加“证据不足则拒答”，报告 R@K、答案准确率、拒答率、幻觉率和 p95 延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：34 · 长视频理解：视觉 token 压缩、时间定位与长上下文](../../03-video/34-long-video-understanding/README.md) · [下一站：36 · ColPali →](../36-colpali/README.md)
