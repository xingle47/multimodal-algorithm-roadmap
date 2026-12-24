# 14 · Qwen3-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Qwen3-VL Technical Report**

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

Qwen3-VL 是 Qwen 系列当时最新的多模态模型家族，重点看 interleaved-MRoPE、DeepStack、长上下文和推理模式。

## 原始论文

- **标题**：Qwen3-VL Technical Report
- **作者**：Qwen Team
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2511.21631](https://arxiv.org/abs/2511.21631)
- **PDF**：[arxiv.org/pdf/2511.21631](https://arxiv.org/pdf/2511.21631)

## 官方资源

- [官方代码（QwenLM/Qwen3-VL）](https://github.com/QwenLM/Qwen3-VL)
- [官方 cookbooks](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)
- [官方权重（Qwen3-VL-8B-Instruct）](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)

## 学习仓库与补充资料

- [Qwen3-VL 官方示例](https://github.com/QwenLM/Qwen3-VL)
- [Qwen3-VL 官方 cookbooks](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks)

## 读完要能回答

1. interleaved-MRoPE 如何同时建模空间和时间位置？
2. DeepStack 为什么要融合 ViT 的多层特征？
3. 256K 上下文窗口对图像/视频/文档有什么意义？
4. instruct 和 thinking 模式分别适合什么任务？
5. dense 和 MoE 版本如何选择？

## 机制实验（本地可跑）

在 5090 上跑 Qwen3-VL-4B/8B Instruct，测试多图、长文档和视频；比较 instruct 与 thinking 模式的准确率、token 延迟和显存。若显存不足，优先尝试量化版本。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Qwen2.5-VL](../13-qwen2.5-vl/README.md) · [下一站：InternVL →](../15-internvl/README.md)
