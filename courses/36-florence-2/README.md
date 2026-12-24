# 36 · Florence-2

> G · 生成模型（选修）　｜　选修　｜　主论文：**Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks**

> **提示**：Microsoft 没有单独维护的 Florence-2 PyTorch 训练仓库；官方权重和 PyTorch 推理实现由 Hugging Face Transformers 提供。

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

Florence-2 用统一 seq2seq 模型和任务 prompt 处理 caption、检测、分割、OCR 等多任务，是“一个模型多种视觉任务”的代表。

## 原始论文

- **标题**：Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks
- **作者**：Bin Xiao, Haiping Wu, Weijian Xu, Xiyang Dai, Houdong Hu, Yumao Lu, Michael Zeng, Ce Liu, Lu Yuan
- **发表**：CVPR 2024（2024）
- **arXiv**：[abs/2311.06242](https://arxiv.org/abs/2311.06242)
- **PDF**：[arxiv.org/pdf/2311.06242](https://arxiv.org/pdf/2311.06242)

## 官方资源

- [官方权重（Florence-2-base）](https://huggingface.co/microsoft/Florence-2-base)
- [官方技术文档（Hugging Face Florence-2）](https://huggingface.co/docs/transformers/en/model_doc/florence2)
- [官方实现路径（Transformers Florence-2）](https://github.com/huggingface/transformers/tree/main/src/transformers/models/florence2)

## 学习仓库与补充资料

- [Transformers Florence-2 文档](https://huggingface.co/docs/transformers/en/model_doc/florence2)
- [Florence-2 模型卡](https://huggingface.co/microsoft/Florence-2-base)

## 读完要能回答

1. Florence-2 如何用文本 prompt 切换视觉任务？
2. seq2seq 输出如何同时表示 caption、检测框、分割和 OCR？
3. 为什么统一输出格式比多个任务头更适合多任务？
4. 任务 prompt/任务 token 的表示方式是什么？
5. Florence-2 的限制在哪里？

## 机制实验（本地可跑）

实现任务 prompt token + 简单 seq2seq 头：给定不同 task token，在 CIFAR-10 小样本上分别做分类/描述式输出，验证任务切换。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Flow Matching、Rectified Flow 与 DiT](../flow-matching-dit/README.md) · [下一站：Show-o →](../37-show-o/README.md)
