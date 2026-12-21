# 14 · Qwen3-VL

> P1 · VLM 家族（扩展阅读）　｜　原始论文：**Qwen3-VL Technical Report**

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

## RTX 5090 实践任务

在 5090 上跑 Qwen3-VL-4B/8B Instruct，测试多图、长文档和视频；比较 instruct 与 thinking 模式的准确率、token 延迟和显存。若显存不足，优先尝试量化版本。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Qwen2.5-VL](../13-qwen2.5-vl/README.md) · [下一站：InternVL →](../15-internvl/README.md)
