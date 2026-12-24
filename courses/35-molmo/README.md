# 35 · Molmo & PixMo

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models**

> **提示**：Molmo 的 7B 权重约 30GB；本课先实现 pointing head 的原理验证，权重下载按显存/磁盘预算决定。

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

Molmo/PixMo 把“开放权重 + 开放数据 + pointing 能力”放在一起，重点看如何不依赖闭源 VLM 生成数据，以及模型如何输出图像坐标。

## 原始论文

- **标题**：Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models
- **作者**：Matt Deitke 等（Ai2 / Allen Institute for AI）
- **发表**：CVPR 2025（2024）
- **arXiv**：[abs/2409.17146](https://arxiv.org/abs/2409.17146)
- **PDF**：[arxiv.org/pdf/2409.17146](https://arxiv.org/pdf/2409.17146)

## 官方资源

- [官方代码（allenai/molmo）](https://github.com/allenai/molmo)
- [官方权重（Molmo-7B-D-0924）](https://huggingface.co/allenai/Molmo-7B-D-0924)
- [官方项目页](https://molmo.allenai.org/)

## 学习仓库与补充资料

- [Molmo 官方仓库](https://github.com/allenai/molmo)
- [Molmo 项目页](https://molmo.allenai.org/)

## 读完要能回答

1. Molmo 与 PixMo 分别解决了“模型”与“数据”的什么问题？
2. pointing 输出是如何参数化的？和 grounding 的坐标文本有什么不同？
3. 完全开放的数据如何避免训练数据来自闭源模型？
4. Molmo 的视觉编码器和连接器设计是什么？
5. 开放数据在许可、清洗和评测上有什么额外成本？

## 机制实验（本地可跑）

实现 pointing head：在 CIFAR-10 图像上预测单个点坐标，用归一化坐标回归/网格分类做一个小实验，并评估坐标误差。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Cambrian-1](../33-cambrian-1/README.md)
