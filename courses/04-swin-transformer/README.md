# 04 · Swin Transformer

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Swin Transformer: Hierarchical Vision Transformer using Shifted Windows**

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

## 机制实验（本地可跑）

用 timm 加载 Swin-T，在一个小型分类数据集上微调；打印不同 stage 的 feature map 尺寸，解释层级结构如何为检测/分割服务。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：ResNet](../02-resnet/README.md) · [下一站：VLM 入门综述 →](../10-vlm-survey/README.md)
