# 18 · InternVL3

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models**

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

InternVL3 重点在“原生多模态预训练”和训练/测试配方，适合研究如何把图文混合训练流程做得更干净。

## 原始论文

- **标题**：InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models
- **作者**：Jinguo Zhu, Weiyun Wang 等（InternVL Team）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2504.10479](https://arxiv.org/abs/2504.10479)
- **PDF**：[arxiv.org/pdf/2504.10479](https://arxiv.org/pdf/2504.10479)

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL3-8B）](https://huggingface.co/OpenGVLab/InternVL3-8B)

## 学习仓库与补充资料

- [InternVL 官方 README 与训练说明](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. native multimodal pretraining 与先训练 LLM 再接入视觉有什么差别？
2. V2PE（Variable Visual Position Encoding）有什么作用？
3. 图文混合训练如何处理不同任务的 loss 和模板？
4. test-time scaling 对结果有什么影响？
5. InternVL3 与 InternVL2.5 最关键的变化是什么？

## 机制实验（本地可跑）

本地运行 InternVL3-8B，对比 InternVL2.5-8B 在 OCR、图表、多图任务上的输出；尝试用官方 prompt 模板复现一组评测结果。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：InternVL 2.5](../17-internvl-2.5/README.md) · [下一站：InternVL 3.5 →](../19-internvl-3.5/README.md)
