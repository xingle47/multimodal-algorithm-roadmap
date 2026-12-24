# MM3 · 多模态数据工程：过滤、去重、配比与许可

> M3 · 数据、评测与对齐　｜　必修　｜　主论文：**DataComp: In search of the next generation of multimodal datasets**

> **提示**：数据课程的成功标准不是“洗得越多越好”，而是每个过滤步骤都能解释它保留/删除了什么。

## 先修

05 · CLIP

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

多模态模型的能力差距往往来自数据：噪声 caption、重复图片、分辨率不均衡、类别失衡和评测泄漏。DataComp 把“数据筛选”变成了可比较的实验，而不是凭感觉清洗。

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

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：LLaVA-OneVision](../34-llava-onevision/README.md) · [下一站：多模态评测：指标、分层、异常样本与置信区间 →](../multimodal-evaluation/README.md)
