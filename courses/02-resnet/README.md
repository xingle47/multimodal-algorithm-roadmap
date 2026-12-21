# 02 · ResNet

> P1 · 基础　｜　原始论文：**Deep Residual Learning for Image Recognition**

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

ResNet 解决了深层网络的退化问题，是 CNN 视觉编码器的基准。理解 residual connection，是后面读 ViT、Swin 和混合视觉编码器的前提。

## 原始论文

- **标题**：Deep Residual Learning for Image Recognition
- **作者**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
- **发表**：CVPR 2016（2016）
- **arXiv**：[abs/1512.03385](https://arxiv.org/abs/1512.03385)
- **PDF**：[arxiv.org/pdf/1512.03385](https://arxiv.org/pdf/1512.03385)

## 官方资源

- [原始实现（Caffe）](https://github.com/KaimingHe/deep-residual-networks)
- [技术文档（torchvision 模型）](https://pytorch.org/vision/stable/models.html)

## 学习仓库与补充资料

- [timm（PyTorch Image Models）](https://github.com/huggingface/pytorch-image-models)
- [pytorch-cifar 小项目合集](https://github.com/kuangliu/pytorch-cifar)

## 读完要能回答

1. “退化”与“过拟合”有什么区别？ResNet 论文用什么实验区分二者？
2. 残差块的恒等映射为什么让极深网络更容易优化？
3. Bottleneck 结构中 1×1 卷积的作用是什么？
4. ResNet 和 VGG/Plain CNN 的核心差别是什么？
5. 为什么 VLM 的视觉编码器经常继承 ResNet 或 ViT 的预训练权重？

## RTX 5090 实践任务

用 torchvision 在 CIFAR-10 上训练 ResNet-18；再自己实现一个去掉 shortcut 的 plain 版本做对照。记录最佳精度、参数量、训练曲线和退化现象。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Transformer](../01-transformer/README.md) · [下一站：ViT →](../03-vit/README.md)
