# 29 · ImageBind

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**ImageBind: One Embedding Space To Bind Them All**

> **提示**：ImageBind 的代码和权重使用非商业研究许可（CC BY-NC 4.0 系列）；本仓库只做学习复现，不用于商业分发。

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

ImageBind 只用图像与其他模态的配对数据，就把图像、文本、音频、深度、热成像和 IMU 映射到同一个共享空间，是“多模态通用表征”的代表作。

## 原始论文

- **标题**：ImageBind: One Embedding Space To Bind Them All
- **作者**：Rohit Girdhar, Alaaeldin El-Nouby, Zhuang Liu, Mannat Singh, Kalyan Vasudev Alwala, Armand Joulin, Ishan Misra
- **发表**：CVPR 2023（2023）
- **arXiv**：[abs/2305.05665](https://arxiv.org/abs/2305.05665)
- **PDF**：[arxiv.org/pdf/2305.05665](https://arxiv.org/pdf/2305.05665)

## 官方资源

- [官方代码（facebookresearch/ImageBind）](https://github.com/facebookresearch/ImageBind)
- [官方项目页](https://facebookresearch.github.io/ImageBind/)
- [官方权重下载说明](https://github.com/facebookresearch/ImageBind#download)

## 学习仓库与补充资料

- [官方仓库](https://github.com/facebookresearch/ImageBind)
- [ImageBind 论文项目页](https://facebookresearch.github.io/ImageBind/)

## 读完要能回答

1. 为什么只靠图像与其他模态的配对，就能把所有模态绑定到同一个空间？
2. 多模态对比损失如何定义正负样本？
3. 共享嵌入空间带来的 emergent zero-shot 能力是什么？
4. ImageBind 的模态扩展方式与 CLIP 有什么异同？
5. 这个工作对多模态检索、生成和机器人感知有什么启发？

## 机制实验（本地可跑）

实现一个三模态共享空间的对比对齐玩具模型（图像/文本/伪音频），训练时只提供图像-文本和图像-伪音频正样本，验证训练后两种跨模态检索都成立。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Kimi-VL](../26-kimi-vl/README.md) · [下一站：InstructBLIP →](../30-instructblip/README.md)
