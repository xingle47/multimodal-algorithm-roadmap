# MM1 · 视觉自监督：对比学习与掩码建模

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**A Simple Framework for Contrastive Learning of Visual Representations**

> **提示**：本课是 CLIP 的前置，不是要你把 SimCLR/MAE/DINO 都复现一遍；重点是理解对比式与生成式自监督的目标差异。

## 先修

03 · ViT

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

CLIP 不是从零发明的“图文对齐”。它之前有 SimCLR/MoCo 的对比学习、MAE/BEiT 的掩码建模和 DINO 的自蒸馏。理解这些目标，才能判断一个视觉编码器为什么好、数据效率为什么高。

## 原始论文

- **标题**：A Simple Framework for Contrastive Learning of Visual Representations
- **作者**：Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton
- **发表**：ICML 2020（2020）
- **arXiv**：[abs/2002.05709](https://arxiv.org/abs/2002.05709)
- **PDF**：[arxiv.org/pdf/2002.05709](https://arxiv.org/pdf/2002.05709)

## 扩展论文

- [Momentum Contrast for Unsupervised Visual Representation Learning (1911.05722)](https://arxiv.org/abs/1911.05722)
- [Masked Autoencoders Are Scalable Vision Learners (2111.06377)](https://arxiv.org/abs/2111.06377)
- [Emerging Properties in Self-Supervised Vision Transformers (2104.14294)](https://arxiv.org/abs/2104.14294)
- [BEiT: BERT Pre-Training of Image Transformers (2106.08254)](https://arxiv.org/abs/2106.08254)

## 官方资源

- [SimCLR 官方仓库（TensorFlow）](https://github.com/google-research/simclr)
- [MAE 官方仓库（PyTorch）](https://github.com/facebookresearch/mae)

## 学习仓库与补充资料

- [sthalles/SimCLR（PyTorch）](https://github.com/sthalles/SimCLR)
- [MoCo 官方仓库（PyTorch）](https://github.com/facebookresearch/moco)
- [DINO 官方仓库（PyTorch）](https://github.com/facebookresearch/dino)
- [OpenCLIP（CLIP/对比学习参考实现）](https://github.com/mlfoundations/open_clip)

## 读完要能回答

1. NT-Xent loss 为什么用同一张图的两个增强视图作为正样本？temperature 控制什么？
2. MoCo 的 momentum encoder 和队列在解决什么问题？为什么不能只用普通负样本？
3. MAE 为什么 mask 比例很高（如 75%）还只编码可见 patch？
4. DINO 的 teacher-student 自蒸馏为什么能学到语义结构？
5. BEiT 的离散视觉 token 是怎么来的？和 CLIP 的连续特征有什么不同？
6. 这些自监督方法怎样影响 VLM 的视觉编码器迁移性？

## 机制实验（本地可跑）

实现 NT-Xent、InfoNCE 和简单的两视图增强（随机裁剪/翻转/颜色抖动）；在 CIFAR-10 子集上训练一个小 CNN，做线性 probe 对比 supervised 基线；再实现 MAE 的 patch 随机 mask 和重建 loss，检查 mask ratio 对重建损失的影响。

## 真实任务（作品集）

下载 MAE 或 DINOv2 的一个小型预训练编码器，冻住 backbone 做线性 probe（CIFAR-10/100 或小型分类集）；与从头训练的 ResNet 使同样的数据预算对比，报告数据量、冻结/解冻和线性 probe 精度。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：ViT](../03-vit/README.md) · [下一站：CLIP →](../05-clip/README.md)
