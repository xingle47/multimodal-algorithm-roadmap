# 17 · InternVL 2.5

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling**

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

InternVL 2.5 把改进拆成 model、data 和 test-time scaling 三条线，并推出多尺寸模型，便于做对照实验。

## 原始论文

- **标题**：Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling
- **作者**：Zhe Chen 等（InternVL Team）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2412.05271](https://arxiv.org/abs/2412.05271)
- **PDF**：[arxiv.org/pdf/2412.05271](https://arxiv.org/pdf/2412.05271)

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL2.5-8B）](https://huggingface.co/OpenGVLab/InternVL2_5-8B)

## 学习仓库与补充资料

- [InternVL 官方 README 与模型列表](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. Model scaling、data scaling 和 test-time scaling 分别指什么？
2. MPO（Multimodal Preference Optimization）解决什么问题？
3. 多尺寸模型如何帮助选择部署方案？
4. 为什么说数据质量比单纯增加数据量更重要？
5. InternVL 2.5 的性能提升来自哪些部分？

## 机制实验（本地可跑）

在 5090 上跑 InternVL2_5-8B，做一个 100 条的 OCR/图表评测；如果资源允许，对比 original 与 MPO 版本，记录准确率与输出风格差异。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：InternVL 1.5](../16-internvl-1.5/README.md) · [下一站：InternVL3 →](../18-internvl3/README.md)
