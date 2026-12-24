# 37 · Show-o

> G · 生成模型（选修）　｜　选修　｜　主论文：**Show-o: One Single Transformer to Unify Multimodal Understanding and Generation**

> **提示**：Show-o 仓库同时包含 Show-o2 等后续版本；本地代码应记录克隆 commit 和示例版本，避免不同代际混淆。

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

Show-o 用一个 Transformer 同时做多模态理解（自回归）和图像生成（离散扩散），是理解“统一理解与生成”路线的重要论文。

## 原始论文

- **标题**：Show-o: One Single Transformer to Unify Multimodal Understanding and Generation
- **作者**：Jinheng Xie, Weijia Mao, Zechen Bai, David Junhao Zhang, Weihao Wang, Kevin Qinghong Lin, Yuchao Gu, Zhijie Chen, Zhenheng Yang, Mike Zheng Shou
- **发表**：ICLR 2025（2024）
- **arXiv**：[abs/2408.12528](https://arxiv.org/abs/2408.12528)
- **PDF**：[arxiv.org/pdf/2408.12528](https://arxiv.org/pdf/2408.12528)

## 官方资源

- [官方代码（showlab/Show-o）](https://github.com/showlab/Show-o)
- [官方权重（showlab/show-o）](https://huggingface.co/showlab/show-o)

## 学习仓库与补充资料

- [Show-o 官方仓库](https://github.com/showlab/Show-o)
- [Show-o 模型卡](https://huggingface.co/showlab/show-o)

## 读完要能回答

1. 自回归建模和离散扩散建模分别适合什么模态？
2. Show-o 如何在一个 Transformer 中切换两种建模方式？
3. 图像离散 token 与文本 token 如何共享词表/位置空间？
4. 统一理解与生成时，loss 如何加权？
5. Show-o 与纯自回归统一模型（如 Chameleon/Janus）的差异是什么？

## 机制实验（本地可跑）

实现一个最小“自回归头 + 离散掩码/扩散头”的双头 Transformer，用 CIFAR-10 小样本验证文本 token loss 和图像 token loss 能同时反传。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Florence-2](../36-florence-2/README.md) · [下一站：Janus →](../38-janus/README.md)
