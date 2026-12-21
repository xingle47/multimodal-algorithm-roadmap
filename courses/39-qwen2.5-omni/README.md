# 39 · Qwen2.5-Omni

> P2 · 统一与全模态　｜　原始论文：**Qwen2.5-Omni Technical Report**

> **提示**：本课重点是多模态时间位置编码和 Thinker/Talker 数据流；本地完整权重按显存预算选择，默认不下载 7B。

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

Qwen2.5-Omni 处理文本、图像、音频和视频，并能流式输出文本与语音；重点看 Thinker-Talker 架构、TMRoPE 和音视频时间对齐。

## 原始论文

- **标题**：Qwen2.5-Omni Technical Report
- **作者**：Jin Xu, Zhifang Guo, Jinzheng He, Hangrui Hu, Ting He, Shuai Bai 等（Qwen Team）
- **发表**：arXiv 2025 / 技术报告（2025）
- **arXiv**：[abs/2503.20215](https://arxiv.org/abs/2503.20215)
- **PDF**：[arxiv.org/pdf/2503.20215](https://arxiv.org/pdf/2503.20215)

## 官方资源

- [官方代码（QwenLM/Qwen2.5-Omni）](https://github.com/QwenLM/Qwen2.5-Omni)
- [官方权重（Qwen2.5-Omni-3B）](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)

## 学习仓库与补充资料

- [Qwen2.5-Omni 官方仓库](https://github.com/QwenLM/Qwen2.5-Omni)
- [Qwen2.5-Omni-3B 模型卡](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)

## 读完要能回答

1. Thinker 和 Talker 各自负责什么？
2. TMRoPE 如何把音频、视频和文本的时间位置统一起来？
3. 流式语音生成为什么要求 token 级延迟控制？
4. 音频编码器和视觉编码器的特征如何对齐到文本空间？
5. Omni 模型在训练数据和推理调度上比纯 VLM 多了什么？

## RTX 5090 实践任务

实现 TMRoPE 的最小位置编码：给文本、音频帧和视频帧分别生成时间索引，拼接后检查位置编码随时间的单调性与对齐关系。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Janus](../38-janus/README.md) · [下一站：ColPali →](../40-colpali/README.md)
