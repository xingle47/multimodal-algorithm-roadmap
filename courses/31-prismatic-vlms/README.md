# 31 · Prismatic VLMs

> M2 · VLM 架构与训练　｜　必修　｜　主论文：**Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models**

> **提示**：这篇是设计空间研究，核心是“实验方法”。本地实现重点是可控配置和可复现消融，不是复刻全部训练规模。

## 先修

无

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

这篇论文用控制变量法系统比较视觉 backbone、像素预处理、projector、LLM 和训练数据，把“为什么 VLM 有效”从经验判断变成了有证据的设计空间研究。

## 原始论文

- **标题**：Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models
- **作者**：Siddharth Karamcheti, Suraj Nair, Ashwin Balakrishna, Percy Liang, Thomas Kollar, Dorsa Sadigh
- **发表**：ICML 2024（2024）
- **arXiv**：[abs/2402.07865](https://arxiv.org/abs/2402.07865)
- **PDF**：[arxiv.org/pdf/2402.07865](https://arxiv.org/pdf/2402.07865)

## 官方资源

- [官方代码（TRI-ML/prismatic-vlms）](https://github.com/TRI-ML/prismatic-vlms)
- [官方代码说明](https://github.com/TRI-ML/prismatic-vlms#usage)

## 学习仓库与补充资料

- [Prismatic VLMs 官方仓库](https://github.com/TRI-ML/prismatic-vlms)
- [PaliGemma / LLaVA-1.5 的对照基线](https://github.com/haotian-liu/LLaVA)

## 读完要能回答

1. 视觉 backbone 的选择、像素预处理和 projector 分别贡献多少？
2. 为什么控制变量实验比单纯堆参数更有价值？
3. 如何定义公平的 VLM 评测协议？
4. 视觉特征分辨率、token 数与语言模型规模之间如何权衡？
5. 如果你只能改一个设计变量，应该改什么？

## 机制实验（本地可跑）

实现一个最小 VLM 配置器：同一个语言骨干下比较 linear projector、MLP projector 和不同视觉 token 数；用 CIFAR-10 小样本做固定预算消融，记录 loss 和准确率。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：LLaVA-1.5](../09-llava-1.5/README.md) · [下一站：What Matters When Building VLMs →](../32-what-matters-vlm/README.md)
