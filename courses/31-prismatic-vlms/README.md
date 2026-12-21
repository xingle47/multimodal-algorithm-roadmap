# 31 · Prismatic VLMs

> P2 · 设计与训练配方　｜　原始论文：**Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models**

> **提示**：这篇是设计空间研究，核心是“实验方法”。本地实现重点是可控配置和可复现消融，不是复刻全部训练规模。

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

## RTX 5090 实践任务

实现一个最小 VLM 配置器：同一个语言骨干下比较 linear projector、MLP projector 和不同视觉 token 数；用 CIFAR-10 小样本做固定预算消融，记录 loss 和准确率。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：InstructBLIP](../30-instructblip/README.md) · [下一站：What Matters When Building VLMs →](../32-what-matters-vlm/README.md)
