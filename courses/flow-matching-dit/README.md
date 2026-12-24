# G3 · Flow Matching、Rectified Flow 与 DiT

> G · 生成模型（选修）　｜　选修　｜　主论文：**Flow Matching for Generative Modeling**

> **提示**：本课默认你已做过 G1 的 2D DDPM 实验；若没做，先补 G1，否则会把 time embedding、采样器混在一起。

## 先修

G1 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance、L1 · LLM 组件：Tokenizer、归一化、激活与解码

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

Flow matching/rectified flow 是 Stable Diffusion 3、FLUX 等新一代生成模型的核心训练框架。它把生成看成从噪声到数据的连续流，DiT 则用 Transformer 代替 U-Net。你需要理解连续时间、条件流、Euler/Heun 采样和 Transformer 生成主干。

## 原始论文

- **标题**：Flow Matching for Generative Modeling
- **作者**：Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le
- **发表**：ICLR 2023（2023）
- **arXiv**：[abs/2210.02747](https://arxiv.org/abs/2210.02747)
- **PDF**：[arxiv.org/pdf/2210.02747](https://arxiv.org/pdf/2210.02747)

## 扩展论文

- [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow (2209.03003)](https://arxiv.org/abs/2209.03003)
- [Scalable Diffusion Models with Transformers (2212.09748)](https://arxiv.org/abs/2212.09748)
- [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (2403.03206)](https://arxiv.org/abs/2403.03206)
- [Flow Matching Guide and Code (2412.06264)](https://arxiv.org/abs/2412.06264)

## 官方资源

- [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching)
- [facebookresearch/DiT](https://github.com/facebookresearch/DiT)
- [Hugging Face Diffusers Flow Matching](https://huggingface.co/docs/diffusers/index)

## 学习仓库与补充资料

- [Stable Diffusion 3 论文](https://arxiv.org/abs/2403.03206)
- [Rectified Flow 项目](https://github.com/gnobitab/RectifiedFlow)
- [DiT 官方仓库](https://github.com/facebookresearch/DiT)

## 读完要能回答

1. Flow matching 与扩散模型的目标分别是什么？时间方向和噪声路径有什么差别？
2. conditional flow matching 的回归目标和真实边缘流的关系是什么？
3. 直线路径/rectified flow 为什么可以用更少步数采样？
4. DiT 如何用 patchify、adaLN-Zero 和时间步条件处理 Transformer？
5. 噪声时间表、guidance、参数化和分辨率如何影响训练稳定性？
6. 为什么生成模型越来越多用 flow matching，而不是 DDPM？

## 机制实验（本地可跑）

从零实现 conditional flow matching：采样 x0~N(0,I) 与 x1~数据，构造线性插值 x_t=(1-t)x0+t x1，回归速度 v=x1-x0；训练一个 2D MLP，比较 Euler/Heun、1/10/50 步采样和不同时间采样分布的质量。再实现一个极小的 DiT block（patchify + adaLN-Zero），用 shape 和梯度测试验证。

## 真实任务（作品集）

在 CIFAR-10 或小图像集上训练一个小 DiT/Flow Matching 模型，比较与 DDPM 在相同参数量、步数下的生成质量/训练稳定性/采样时间；或加载 SD3/FLUX 做推理，记录 patch 数、显存和采样步数。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：VQ-VAE、离散 token 与自回归视觉生成](../vq-autoregressive-generation/README.md) · [下一站：Florence-2 →](../36-florence-2/README.md)
