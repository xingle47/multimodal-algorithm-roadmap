# 03 · ViT

> P1 · 基础　｜　原始论文：**An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale**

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

ViT 把图像切成 patch 当作 token，是几乎所有 VLM 视觉编码器的共同起点。

## 原始论文

- **标题**：An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
- **作者**：Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby
- **发表**：ICLR 2021（2021）
- **arXiv**：[abs/2010.11929](https://arxiv.org/abs/2010.11929)
- **PDF**：[arxiv.org/pdf/2010.11929](https://arxiv.org/pdf/2010.11929)

## 官方资源

- [官方代码（google-research/vision_transformer）](https://github.com/google-research/vision_transformer)
- [技术文档（Hugging Face ViT）](https://huggingface.co/docs/transformers/model_doc/vit)

## 学习仓库与补充资料

- [lucidrains/vit-pytorch（从零实现）](https://github.com/lucidrains/vit-pytorch)
- [timm 的 ViT 实现与预训练权重](https://github.com/huggingface/pytorch-image-models)

## 读完要能回答

1. 一张图是怎样变成一串 token 的？patch size 如何影响显存和效果？
2. class token 和全局池化有什么差别？
3. ViT 为什么在大规模预训练后才会超过 CNN？
4. 分辨率变化时位置编码如何处理？
5. ViT 的 self-attention 计算复杂度是什么？

## RTX 5090 实践任务

实现一个 ViT-Tiny，在 CIFAR-10 上从头训练；或加载 timm/官方权重做微调。与相近参数量的 ResNet 对比，记录数据量、训练轮数和最终精度。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：ResNet](../02-resnet/README.md) · [下一站：Swin Transformer →](../04-swin-transformer/README.md)
