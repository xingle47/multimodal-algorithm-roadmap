# 27 · Flamingo

> P2 · 架构与对齐　｜　原始论文：**Flamingo: a Visual Language Model for Few-Shot Learning**

> **提示**：Google DeepMind 没有公开 Flamingo 官方权重和训练代码；本课程以 OpenFlamingo 这一 PyTorch 复刻为主，并保留 lucidrains 的轻量教学实现。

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

Flamingo 是 few-shot VLM 的里程碑：视觉编码器 + Perceiver Resampler + 门控交叉注意力 + 冻结 LLM，用交错图文序列处理多图/视频。

## 原始论文

- **标题**：Flamingo: a Visual Language Model for Few-Shot Learning
- **作者**：Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc 等（Google DeepMind）
- **发表**：NeurIPS 2022（2022）
- **arXiv**：[abs/2204.14198](https://arxiv.org/abs/2204.14198)
- **PDF**：[arxiv.org/pdf/2204.14198](https://arxiv.org/pdf/2204.14198)

## 官方资源

- 这个主题没有独立的官方代码仓库；以原始论文、官方模型仓库和下面的课程资料为主。

## 学习仓库与补充资料

- [OpenFlamingo：高 star PyTorch 复刻](https://github.com/mlfoundations/open_flamingo)
- [OpenFlamingo-4B-vitl-rpj3b-langinstruct 权重](https://huggingface.co/openflamingo/OpenFlamingo-4B-vitl-rpj3b-langinstruct)
- [lucidrains/flamingo-pytorch（轻量教学复刻）](https://github.com/lucidrains/flamingo-pytorch)

## 读完要能回答

1. 为什么 Flamingo 要冻结图像编码器和 LLM？
2. Perceiver Resampler 如何把变长的视觉特征压成固定数量的视觉 token？
3. 门控交叉注意力（gated cross-attention）中的门控为什么初始化为 0？
4. 交错图文序列如何实现多图/视频输入？
5. Flamingo 与 LLaVA 的连接方式有什么本质差别？

## RTX 5090 实践任务

实现一个最小 Perceiver Resampler 和 gated cross-attention：视觉特征长度从 16 压到 4，门控从 0 初始化，用一个 CIFAR-10 小 batch 检查输出 shape 和梯度。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Kimi-VL](../26-kimi-vl/README.md) · [下一站：SigLIP →](../28-siglip/README.md)
