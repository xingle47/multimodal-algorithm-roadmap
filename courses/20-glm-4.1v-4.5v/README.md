# 20 · GLM-4.1V / GLM-4.5V

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning**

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

这条线强调可扩展的强化学习和多模态推理，适合关注 VLM 的 reasoning、GUI Agent、grounding 方向。

## 原始论文

- **标题**：GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
- **作者**：GLM-V Team（Zhipu AI / Z.ai）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2507.01006](https://arxiv.org/abs/2507.01006)
- **PDF**：[arxiv.org/pdf/2507.01006](https://arxiv.org/pdf/2507.01006)

## 官方资源

- [官方代码（zai-org/GLM-V）](https://github.com/zai-org/GLM-V)
- [官方权重（GLM-4.1V-9B-Thinking）](https://huggingface.co/zai-org/GLM-4.1V-9B-Thinking)
- [官方权重（GLM-4.5V）](https://huggingface.co/zai-org/GLM-4.5V)

## 学习仓库与补充资料

- [GLM-V 官方 README 与 GUI Agent 示例](https://github.com/zai-org/GLM-V)
- [GLM-V 多模态示例](https://github.com/zai-org/GLM-V/tree/main/examples)

## 读完要能回答

1. GLM-4.1V-Thinking 与 GLM-4.5V 的定位有什么差别？
2. 课程式强化学习（curriculum RL）如何安排训练难度？
3. 多模态 RL 的 reward 如何设计？会不会奖励到格式而不是内容？
4. GUI Agent、grounding、OCR 任务如何统一到同一个模型？
5. reasoning 模式带来的质量提升与延迟代价如何权衡？

## 机制实验（本地可跑）

在 5090 上加载 GLM-4.1V-9B-Thinking（优先量化）做图表推理和 OCR；记录 thinking 输出长度、显存和延迟，并与 Qwen2.5-VL-7B 在同 20 条样本上对比。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：InternVL 3.5](../19-internvl-3.5/README.md) · [下一站：MiniCPM-V →](../21-minicpm-v/README.md)
