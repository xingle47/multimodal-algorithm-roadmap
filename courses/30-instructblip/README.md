# 30 · InstructBLIP

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning**

> **提示**：InstructBLIP 的完整权重较大；4090/5090 单卡上务必用 QLoRA/量化推理，本课首先跑通结构和单 batch 前向。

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

InstructBLIP 把 BLIP-2 的 Q-Former 改成 instruction-aware：文本指令不仅进入 LLM，也参与 Q-Former 的 query 生成，是视觉指令微调从“能对话”走向“能遵循任务”的关键一步。

## 原始论文

- **标题**：InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning
- **作者**：Wenliang Dai, Junnan Li, Dongxu Li, Anthony Meng Huat Tiong, Junqi Zhao, Weisheng Wang, Boyang Li, Pascale Fung, Steven Hoi
- **发表**：NeurIPS 2023（2023）
- **arXiv**：[abs/2305.06500](https://arxiv.org/abs/2305.06500)
- **PDF**：[arxiv.org/pdf/2305.06500](https://arxiv.org/pdf/2305.06500)

## 官方资源

- [官方代码（LAVIS / InstructBLIP）](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip)
- [官方权重（InstructBLIP Vicuna-7B）](https://huggingface.co/Salesforce/instructblip-vicuna-7b)
- [官方权重（InstructBLIP Flan-T5-XL）](https://huggingface.co/Salesforce/instructblip-flan-t5-xl)

## 学习仓库与补充资料

- [LAVIS 仓库](https://github.com/salesforce/LAVIS)
- [InstructBLIP 项目说明](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip)

## 读完要能回答

1. InstructBLIP 的 instruction-aware Q-Former 与 BLIP-2 的 Q-Former 差在哪里？
2. 指令文本如何影响视觉 query 的产生？
3. 为什么说 instruction tuning 改变了模型对任务描述的依赖？
4. Q-Former 的 query 数与视觉 token 数如何权衡？
5. InstructBLIP 的训练数据和评测方式有什么特点？

## 机制实验（本地可跑）

实现 instruction-aware Q-Former：同一个图像配不同文本指令时，用指令嵌入调制可学习 query，检查不同指令产生的 query 表示确实不同。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：ImageBind](../29-imagebind/README.md) · [下一站：Cambrian-1 →](../33-cambrian-1/README.md)
