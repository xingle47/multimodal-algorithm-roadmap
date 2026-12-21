# 35 · Molmo & PixMo

> P2 · 设计与训练配方　｜　原始论文：**Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models**

> **提示**：Molmo 的 7B 权重约 30GB；本课先实现 pointing head 的原理验证，权重下载按显存/磁盘预算决定。

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [最小 PyTorch 核心实现（逐行注释）](impl/core.py)
- [可复跑实验](impl/run.py)
- [真实运行结果](impl/results.md)
- [本地官方/参考 PyTorch 源码](code)
- [源码来源、commit 与许可](code/SOURCES.md)
- [论文中英双语精读](paper/bilingual.md)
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

## RTX 5090 实践任务

实现 pointing head：在 CIFAR-10 图像上预测单个点坐标，用归一化坐标回归/网格分类做一个小实验，并评估坐标误差。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：LLaVA-OneVision](../34-llava-onevision/README.md) · [下一站：Florence-2 →](../36-florence-2/README.md)
