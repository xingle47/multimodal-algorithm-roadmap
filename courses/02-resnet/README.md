# 02 · ResNet

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Deep Residual Learning for Image Recognition**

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

## 机制实验（本地可跑）

用 torchvision 在 CIFAR-10 上训练 ResNet-18；再自己实现一个去掉 shortcut 的 plain 版本做对照。记录最佳精度、参数量、训练曲线和退化现象。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：多模态推理与测试时扩展：视觉搜索、CoT、自洽投票](../multimodal-reasoning/README.md) · [下一站：Swin Transformer →](../04-swin-transformer/README.md)
