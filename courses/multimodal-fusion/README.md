# MM2 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**Perceiver: General Perception with Iterative Attention**

> **提示**：本课既服务 Flamingo/BLIP-2，也为后面 Q-Former、Perceiver Resampler 和长视频 token 压缩打基础。

## 先修

05 · CLIP

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

多模态模型的核心设计之一是“模态在哪里融合”：早融合（token 拼接）、晚融合（各自编码后比较）还是交叉注意力/潜变量瓶颈。Perceiver 用少量 latent token 统一处理不同长度和模态的输入，是理解 Flamingo/Perceiver Resampler 的桥梁。

## 原始论文

- **标题**：Perceiver: General Perception with Iterative Attention
- **作者**：Andrew Jaegle, Felix Gimeno, Andrew Brock, Andrew Zisserman, Oriol Vinyals, João Carreira
- **发表**：ICML 2021（2021）
- **arXiv**：[abs/2103.03206](https://arxiv.org/abs/2103.03206)
- **PDF**：[arxiv.org/pdf/2103.03206](https://arxiv.org/pdf/2103.03206)

## 扩展论文

- [ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations (1908.02265)](https://arxiv.org/abs/1908.02265)
- [LXMERT: Learning Cross-Modality Encoder Representations from Transformers (1908.07490)](https://arxiv.org/abs/1908.07490)
- [UNITER: UNiversal Image-TExt Representation Learning (1906.06755)](https://arxiv.org/abs/1906.06755)
- [Flamingo: a Visual Language Model for Few-Shot Learning (2204.14198)](https://arxiv.org/abs/2204.14198)

## 官方资源

- [Perceiver 项目页](https://deepmind.google/discover/blog/perceiver-a-general-purpose-machine-learning-architecture/)

## 学习仓库与补充资料

- [lucidrains/perceiver-pytorch](https://github.com/lucidrains/perceiver-pytorch)
- [OpenFlamingo（视觉交叉注意力）](https://github.com/mlfoundations/open_flamingo)
- [ViLBERT 官方仓库](https://github.com/facebookresearch/vilbert-multi-task)

## 读完要能回答

1. 早融合、晚融合、co-attention、cross-attention 在计算量和信息交互上的取舍是什么？
2. Perceiver 的 latent array 为什么能处理任意模态和任意输入长度？
3. cross-attention 中 query 数量远小于 key/value 数量时，瓶颈在哪里？
4. Flamingo 的 Perceiver Resampler 和 gated cross-attention 为什么可以冻结 LLM？
5. 多模态融合中的 modal dropout / aligned modality dropout 解决什么问题？

## 机制实验（本地可跑）

实现一个 Perceiver IO 最小块：输入两种模态序列（如图像 patch 和文本 token），用可学习 latent queries 做 cross-attention 再 self-attention，比较 latent 数量对参数量、感受野和输出质量的影响。在合成多模态分类任务上对比 concat early fusion、late fusion 与 latent bottleneck。

## 真实任务（作品集）

加载 OpenFlamingo 或 BLIP-2，定位它们的 visual resampler/cross-attention，记录视觉 token 数、latent 数和显存；冻结 LLM 只改 resampler 输出长度，观察指标和延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：SigLIP](../28-siglip/README.md) · [下一站：BLIP →](../06-blip/README.md)
