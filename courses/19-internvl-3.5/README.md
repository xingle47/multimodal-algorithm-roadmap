# 19 · InternVL 3.5

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency**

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

InternVL3.5 更强调通用性、推理和推理效率，适合看开源 VLM 如何向可部署的推理模型演进。

## 原始论文

- **标题**：InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency
- **作者**：Weiyun Wang, Zhangwei Gao 等（InternVL Team）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2508.18265](https://arxiv.org/abs/2508.18265)
- **PDF**：[arxiv.org/pdf/2508.18265](https://arxiv.org/pdf/2508.18265)

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL3.5-8B）](https://huggingface.co/OpenGVLab/InternVL3_5-8B)

## 学习仓库与补充资料

- [InternVL 官方 README](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. InternVL3.5 在推理能力上做了哪些训练/测试改进？
2. 级联式强化学习（cascaded RL）的训练逻辑是什么？
3. 效率优化体现在模型、数据还是推理部署层？
4. 多图、视频、grounding 任务的支持有什么变化？
5. 相较 InternVL3，部署成本如何变化？

## 机制实验（本地可跑）

在 5090 上跑 InternVL3_5-8B，测试多图、视频和 grounding；记录吞吐、显存和延迟。与 InternVL3-8B 做 50 条对比。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：InternVL3](../18-internvl3/README.md) · [下一站：GLM-4.1V / GLM-4.5V →](../20-glm-4.1v-4.5v/README.md)
