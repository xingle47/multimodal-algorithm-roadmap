# G1 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance

> G · 生成模型（选修）　｜　选修　｜　主论文：**Denoising Diffusion Probabilistic Models**

> **提示**：先把概率视角的 q(x_t|x_0) 和 epsilon loss 推清楚；不要一上来就抄 U-Net。

## 先修

P0.1 · 基础诊断（数学·PyTorch·评测）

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

统一多模态模型里的图像生成、视频生成和离散扩散都建立在去噪/分数匹配上。不学 DDPM 的加噪过程、训练目标和采样器，读 Show-o/Janus/DiT 只能停留在结构图。

## 原始论文

- **标题**：Denoising Diffusion Probabilistic Models
- **作者**：Jonathan Ho, Ajay Jain, Pieter Abbeel
- **发表**：NeurIPS 2020（2020）
- **arXiv**：[abs/2006.11239](https://arxiv.org/abs/2006.11239)
- **PDF**：[arxiv.org/pdf/2006.11239](https://arxiv.org/pdf/2006.11239)

## 扩展论文

- [Denoising Diffusion Implicit Models (2010.02502)](https://arxiv.org/abs/2010.02502)
- [Generative Modeling by Estimating Gradients of the Data Distribution (1907.05600)](https://arxiv.org/abs/1907.05600)
- [Score-Based Generative Modeling through Stochastic Differential Equations (2011.13456)](https://arxiv.org/abs/2011.13456)
- [Classifier-Free Diffusion Guidance (2207.12598)](https://arxiv.org/abs/2207.12598)
- [High-Resolution Image Synthesis with Latent Diffusion Models (2112.10752)](https://arxiv.org/abs/2112.10752)

## 官方资源

- [DDPM 官方代码（TensorFlow）](https://github.com/hojonathanho/diffusion)
- [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch)
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)

## 学习仓库与补充资料

- [Diffusers 文档：DiffusionPipeline](https://huggingface.co/docs/diffusers/index)
- [DDIM 原论文作者代码](https://github.com/ermongroup/ddim)
- [Lilian Weng: What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)

## 读完要能回答

1. 前向加噪 q(x_t|x_0) 为什么可以闭式写成高斯？
2. DDPM 的训练目标是去噪 epsilon 还是直接预测 x_0？两者如何互相换算？
3. DDPM 的变分下界里每一项对应什么直觉？
4. DDIM 为什么可以少步数采样？它改变了边缘分布还是生成轨迹？
5. classifier-free guidance 的 w 如何影响多样性和条件一致性？
6. score matching、SDE 和潜空间扩散是什么关系？

## 机制实验（本地可跑）

在同一套 2D toy 数据（双月/棋盘）上从零实现：线性 beta schedule、q_sample、epsilon-prediction loss、DDPM 采样、DDIM 采样和 classifier-free guidance；训练一个小 MLP，比较采样步数与样本质量（分布距离/可视化），并做至少两个消融。

## 真实任务（作品集）

用 Diffusers 训练或微调一个 CIFAR-10/小图像集上的 U-Net 扩散模型（或加载小预训练模型），比较 10/50/200 步采样、有无 guidance 的 FID/人工抽查和生成时间。GPU 不够时优先完成 2D toy 和采样器对照。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：多模态对齐与偏好优化：RLHF、DPO、GRPO](../multimodal-alignment/README.md) · [下一站：VQ-VAE、离散 token 与自回归视觉生成 →](../vq-autoregressive-generation/README.md)
