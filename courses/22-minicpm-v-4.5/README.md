# 22 · MiniCPM-V 4.5

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes**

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

MiniCPM-V 4.5 从架构、数据和训练配方三方面优化效率，适合研究“小模型、强 OCR、视频压缩”。

## 原始论文

- **标题**：MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes
- **作者**：Tianyu Yu 等（MiniCPM-V Team / OpenBMB）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2509.18154](https://arxiv.org/abs/2509.18154)
- **PDF**：[arxiv.org/pdf/2509.18154](https://arxiv.org/pdf/2509.18154)

## 官方资源

- [官方代码（OpenBMB/MiniCPM-V）](https://github.com/OpenBMB/MiniCPM-V)
- [官方权重（MiniCPM-V 4.5）](https://huggingface.co/openbmb/MiniCPM-V-4_5)

## 学习仓库与补充资料

- [MiniCPM-V 官方 README](https://github.com/OpenBMB/MiniCPM-V)
- [MiniCPM-V 官方模型卡](https://huggingface.co/openbmb/MiniCPM-V-4_5)

## 读完要能回答

1. 3D-Resampler 如何压缩视频 token？压缩率与信息损失如何权衡？
2. 统一 OCR 和知识学习的数据配方是什么？
3. fast/deep thinking 的控制逻辑与推理成本是什么？
4. MiniCPM-V 4.5 相对 2.6 的主要升级在哪里？
5. 效率指标应该怎样报告才有可比性？

## 机制实验（本地可跑）

本地运行 MiniCPM-V-4_5，测试视频高帧率理解和长文档 OCR；比较 bf16 与 int4/GGUF 的显存、吞吐和回答质量。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：MiniCPM-V](../21-minicpm-v/README.md) · [下一站：DeepSeek-VL →](../23-deepseek-vl/README.md)
