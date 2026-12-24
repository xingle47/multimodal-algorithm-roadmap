# MM6 · 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用

> R · 检索与文档（选修）　｜　选修　｜　主论文：**Dense Passage Retrieval for Open-Domain Question Answering**

> **提示**：第 40 课 ColPali 是本课在文档图像上的特化；若时间有限，先做本课的 bi-encoder，再读 ColPali。

## 先修

05 · CLIP

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

多模态 RAG 不只是“把图片丢给 VLM”。召回质量、向量归一化、hard negative、rerank、多向量存储和引用证据决定最终答案是否可信。ColPali 是 late interaction 在文档上的一个应用，先补通用检索基础。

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
- [ColPali（本仓库第 40 课）](../40-colpali/README.md)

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

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：长视频理解：视觉 token 压缩、时间定位与长上下文](../long-video-understanding/README.md) · [下一站：ColPali →](../40-colpali/README.md)
