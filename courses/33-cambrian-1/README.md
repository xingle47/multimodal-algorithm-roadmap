# 33 · Cambrian-1

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs**

> **提示**：Cambrian-1 的 3B 权重约 15GB、8B 约 31GB；本课程优先跑通 SVA 结构和轻量实验，权重按需再吃。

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

Cambrian-1 从“视觉中心”出发，系统比较 20 多种视觉编码器、连接器和训练数据，并开源模型、代码、数据和评测套件，是一篇方法 + 资源都很完整的论文。

## 原始论文

- **标题**：Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs
- **作者**：Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Austin Wang, Rob Fergus, Yann LeCun, Saining Xie
- **发表**：NeurIPS 2024（2024）
- **arXiv**：[abs/2406.16860](https://arxiv.org/abs/2406.16860)
- **PDF**：[arxiv.org/pdf/2406.16860](https://arxiv.org/pdf/2406.16860)

## 官方资源

- [官方代码（cambrian-mllm/cambrian）](https://github.com/cambrian-mllm/cambrian)
- [官方权重（Cambrian-phi3-3b）](https://huggingface.co/nyu-visionx/cambrian-phi3-3b)
- [官方权重（Cambrian-8b）](https://huggingface.co/nyu-visionx/cambrian-8b)

## 学习仓库与补充资料

- [Cambrian-1 官方仓库](https://github.com/cambrian-mllm/cambrian)
- [Cambrian-1 模型集合](https://huggingface.co/collections/nyu-visionx/cambrian-1-models)

## 读完要能回答

1. 为什么说视觉表征是当前 MLLM 的瓶颈？
2. Spatial Vision Aggregator（SVA）如何融合多个视觉 backbone？
3. 不同视觉编码器的监督信号和分辨率如何影响 VLM？
4. 如何用 CV-Bench 这类视觉中心 benchmark 做评测？
5. Cambrian-1 的开放数据/代码策略为什么重要？

## 机制实验（本地可跑）

实现一个简化 Spatial Vision Aggregator：两条视觉特征流 + 可学习 query + 空间位置编码，用 CIFAR-10 小 batch 验证跨尺度融合和输出 token 数。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：InstructBLIP](../30-instructblip/README.md) · [下一站：Molmo & PixMo →](../35-molmo/README.md)
