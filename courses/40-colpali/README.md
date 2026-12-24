# 40 · ColPali

> R · 检索与文档（选修）　｜　选修　｜　主论文：**ColPali: Efficient Document Retrieval with Vision Language Models**

## 先修

无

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

ColPali 不做 OCR、也不做文本解析，直接把文档页图像编码成多向量表示，用 late interaction 做检索；非常贴合后端/检索工程背景。

## 原始论文

- **标题**：ColPali: Efficient Document Retrieval with Vision Language Models
- **作者**：Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, Pierre Colombo
- **发表**：ICLR 2025（2024）
- **arXiv**：[abs/2407.01449](https://arxiv.org/abs/2407.01449)
- **PDF**：[arxiv.org/pdf/2407.01449](https://arxiv.org/pdf/2407.01449)

## 官方资源

- [官方代码（illuin-tech/colpali）](https://github.com/illuin-tech/colpali)
- [官方权重（ColPali v1.3）](https://huggingface.co/vidore/colpali-v1.3)

## 学习仓库与补充资料

- [ColPali 官方仓库](https://github.com/illuin-tech/colpali)
- [ColPali v1.3 模型卡](https://huggingface.co/vidore/colpali-v1.3)

## 读完要能回答

1. ColPali 为什么把文档页当图像而不是先 OCR 成文本？
2. late interaction（MaxSim）如何计算 query token 与文档 patch 的相似度？
3. 多向量检索比单向量检索多付出什么存储/计算成本？
4. 如何训练 ColPali 的检索目标？
5. 在 RAG 系统里，ColPali 适合放在哪一段？

## 机制实验（本地可跑）

实现 MaxSim late interaction loss：query 的每个 token 取与文档 patch 的最大相似度再求和，在小规模合成/开源文档页上验证检索排序。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用](../multimodal-retrieval/README.md) · [下一站：OCR 与文档理解：OCR-free、版面与结构化输出 →](../ocr-document-understanding/README.md)
