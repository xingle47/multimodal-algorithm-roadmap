# 41 · Video-LLaVA

> V · 视频（选修）　｜　选修　｜　主论文：**Video-LLaVA: Learning United Visual Representation by Alignment Before Projection**

> **提示**：视频 VLM 的完整权重较大；本课先实现统一视觉投影和时间 token 的原理实验。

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

Video-LLaVA 用统一的视觉表征同时处理图像和视频，核心是“先对齐再投影”，让你理解视频 VLM 如何处理帧序列和跨模态空间。

## 原始论文

- **标题**：Video-LLaVA: Learning United Visual Representation by Alignment Before Projection
- **作者**：Bin Lin, Yang Ye, Bin Zhu, Jiaxi Cui, Munan Ning, Peng Jin, Li Yuan
- **发表**：EMNLP 2024（2023）
- **arXiv**：[abs/2311.10122](https://arxiv.org/abs/2311.10122)
- **PDF**：[arxiv.org/pdf/2311.10122](https://arxiv.org/pdf/2311.10122)

## 官方资源

- [官方代码（PKU-YuanGroup/Video-LLaVA）](https://github.com/PKU-YuanGroup/Video-LLaVA)
- [官方权重（Video-LLaVA-7B-hf）](https://huggingface.co/LanguageBind/Video-LLaVA-7B-hf)

## 学习仓库与补充资料

- [Video-LLaVA 官方仓库](https://github.com/PKU-YuanGroup/Video-LLaVA)
- [Video-LLaVA HF 权重](https://huggingface.co/LanguageBind/Video-LLaVA-7B-hf)

## 读完要能回答

1. 为什么说图像和视频需要在投影之前统一表示？
2. 帧采样、时间位置编码和视觉 token 如何配合？
3. Video-LLaVA 如何处理长视频的上下文预算？
4. 图像/视频混合数据如何互相增强？
5. 视频 VLM 与图像 VLM 在训练和评测上的额外难点是什么？

## 机制实验（本地可跑）

实现共享 projector 的图像/视频输入：把 CIFAR-10 图像和由多帧组成的伪视频送入同一个投影器，加入时间位置编码，检查输出 token 数与 batch 维。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：长视频理解：视觉 token 压缩、时间定位与长上下文](../long-video-understanding/README.md) · [下一站：检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用 →](../multimodal-retrieval/README.md)
