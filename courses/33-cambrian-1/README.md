# 33 · Cambrian-1

> P2 · 设计与训练配方　｜　原始论文：**Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs**

> **提示**：Cambrian-1 的 3B 权重约 15GB、8B 约 31GB；本课程优先跑通 SVA 结构和轻量实验，权重按需再吃。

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

## RTX 5090 实践任务

实现一个简化 Spatial Vision Aggregator：两条视觉特征流 + 可学习 query + 空间位置编码，用 CIFAR-10 小 batch 验证跨尺度融合和输出 token 数。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：What Matters When Building VLMs](../32-what-matters-vlm/README.md) · [下一站：LLaVA-OneVision →](../34-llava-onevision/README.md)
