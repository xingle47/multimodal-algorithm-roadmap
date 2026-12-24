# G2 · VQ-VAE、离散 token 与自回归视觉生成

> G · 生成模型（选修）　｜　选修　｜　主论文：**Neural Discrete Representation Learning**

> **提示**：理解 VQ-VAE 比复现 DALL-E 重要：先确保 quantizer 的梯度和 codebook 统计量正确。

## 先修

G1 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance、03 · ViT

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

VQ-VAE/VQGAN 把图像压缩成离散视觉 token，是 DALL-E、MaskGIT、Janus 等“像语言一样生成图像”的基础。你需要理解 codebook、straight-through、commitment loss、codebook collapse，以及 tokenizer 与自回归模型的分工。

## 原始论文

- **标题**：Neural Discrete Representation Learning
- **作者**：Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu
- **发表**：NeurIPS 2017（2017）
- **arXiv**：[abs/1711.00937](https://arxiv.org/abs/1711.00937)
- **PDF**：[arxiv.org/pdf/1711.00937](https://arxiv.org/pdf/1711.00937)

## 扩展论文

- [Taming Transformers for High-Resolution Image Synthesis (2012.09841)](https://arxiv.org/abs/2012.09841)
- [Zero-Shot Text-to-Image Generation (DALL-E) (2102.12092)](https://arxiv.org/abs/2102.12092)
- [MaskGIT: Masked Generative Image Transformer (2202.04200)](https://arxiv.org/abs/2202.04200)
- [Generative Pretraining from Pixels (2006.11278)](https://arxiv.org/abs/2006.11278)

## 官方资源

- [lucidrains/vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch)
- [Taming Transformers（VQGAN）](https://github.com/CompVis/taming-transformers)
- [Hugging Face VQ-VAE 文档](https://huggingface.co/docs/diffusers/api/models/vq)

## 学习仓库与补充资料

- [DALL-E 官方仓库](https://github.com/openai/DALL-E)
- [MaskGIT](https://github.com/google-research/maskgit)
- [Image GPT / iGPT](https://github.com/openai/image-gpt)

## 读完要能回答

1. VQ-VAE 的 encoder、codebook、decoder 各自输出什么？
2. straight-through estimator 怎样反传离散量化？
3. commitment loss 防止什么？codebook loss 和监督重建 loss 如何配比？
4. codebook collapse 是什么？EMA codebook、dead code 重置和正则如何缓解？
5. 离散视觉 token 如何变成自回归/掩码生成问题？
6. VQGAN 的感知损失和对抗损失为什么改善重建的视觉细节？

## 机制实验（本地可跑）

从零实现一个向量量化器（距离计算、最近邻、STE、commitment loss、EMA 更新），接到小卷积 autoencoder 上训练 CIFAR-10 子集；报告重建 MSE、codebook 使用率、perplexity 和坏样本。再在离散 code 序列上训练一个小型自回归或掩码预测器，展示“先 tokenizer 再生成器”的两阶段流程。

## 真实任务（作品集）

加载一个 VQGAN/Janus 的 tokenizer，检查压缩率、词表大小和单图 token 数；对同一张图片做 token 重建并比较压缩率-细节损失。若显存允许，跑一个小模型文生图，记录 token 数、显存和生成延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：扩散模型基础：DDPM/DDIM、Score 与 Guidance](../diffusion-models/README.md) · [下一站：Flow Matching、Rectified Flow 与 DiT →](../flow-matching-dit/README.md)
