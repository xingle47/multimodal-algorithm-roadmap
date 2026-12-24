# 39 · Qwen2.5-Omni

> A · 音频与语音（选修）　｜　选修　｜　主论文：**Qwen2.5-Omni Technical Report**

> **提示**：本课重点是多模态时间位置编码和 Thinker/Talker 数据流；本地完整权重按显存预算选择，默认不下载 7B。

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

## 机制实验（本地可跑）

实现 TMRoPE 的最小位置编码：给文本、音频帧和视频帧分别生成时间索引，拼接后检查位置编码随时间的单调性与对齐关系。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer](../audio-language-models/README.md) · [下一站：视频时序建模：Tubelet、时空 Attention、VideoMAE →](../video-temporal-modeling/README.md)
