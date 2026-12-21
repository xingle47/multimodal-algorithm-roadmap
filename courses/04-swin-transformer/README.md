# 04 · Swin Transformer

> P1 · 基础　｜　原始论文：**Swin Transformer: Hierarchical Vision Transformer using Shifted Windows**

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

Swin 把 ViT 改造成层级式特征图，并用窗口注意力控制计算量。它是检测、分割、OCR 一类任务常用的视觉 backbone。

## 原始论文

- **标题**：Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
- **作者**：Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo
- **发表**：ICCV 2021（2021）
- **arXiv**：[abs/2103.14030](https://arxiv.org/abs/2103.14030)
- **PDF**：[arxiv.org/pdf/2103.14030](https://arxiv.org/pdf/2103.14030)

## 官方资源

- [官方代码（microsoft/Swin-Transformer）](https://github.com/microsoft/Swin-Transformer)
- [技术文档（Hugging Face Swin）](https://huggingface.co/docs/transformers/model_doc/swin)

## 学习仓库与补充资料

- [timm 的 Swin 实现与预训练权重](https://github.com/huggingface/pytorch-image-models)
- [官方仓库中的检测/分割配置示例](https://github.com/microsoft/Swin-Transformer)

## 读完要能回答

1. 窗口注意力如何把复杂度从全图的平方级降下来？
2. shifted window 为什么能扩大感受野？
3. patch merging 如何产生多尺度特征？
4. 相对位置偏置和绝对位置编码的区别是什么？
5. 为什么 Swin 比普通 ViT 更适合检测和分割？

## RTX 5090 实践任务

用 timm 加载 Swin-T，在一个小型分类数据集上微调；打印不同 stage 的 feature map 尺寸，解释层级结构如何为检测/分割服务。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：ViT](../03-vit/README.md) · [下一站：CLIP →](../05-clip/README.md)
