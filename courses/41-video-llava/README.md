# 41 · Video-LLaVA

> P2 · 检索与视频　｜　原始论文：**Video-LLaVA: Learning United Visual Representation by Alignment Before Projection**

> **提示**：视频 VLM 的完整权重较大；本课先实现统一视觉投影和时间 token 的原理实验。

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

## RTX 5090 实践任务

实现共享 projector 的图像/视频输入：把 CIFAR-10 图像和由多帧组成的伪视频送入同一个投影器，加入时间位置编码，检查输出 token 数与 batch 维。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：ColPali](../40-colpali/README.md)
