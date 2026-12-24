# 09 · LLaVA-1.5

> M2 · VLM 架构与训练　｜　必修　｜　主论文：**Improved Baselines with Visual Instruction Tuning**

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

LLaVA-1.5 用少量工程改动把简单基线做得很强：MLP projector、学术 VQA 数据、正确的 prompt 格式、更高分辨率。它是做实验时最实用的对照基线。

## 原始论文

- **标题**：Improved Baselines with Visual Instruction Tuning
- **作者**：Haotian Liu, Chunyuan Li, Yuheng Li, Yong Jae Lee
- **发表**：CVPR 2024（2024）
- **arXiv**：[abs/2310.03744](https://arxiv.org/abs/2310.03744)
- **PDF**：[arxiv.org/pdf/2310.03744](https://arxiv.org/pdf/2310.03744)

## 官方资源

- [官方代码（与 LLaVA 共用仓库）](https://github.com/haotian-liu/LLaVA)
- [官方项目页](https://llava-vl.github.io/)
- [官方权重（LLaVA-1.5-7B）](https://huggingface.co/liuhaotian/llava-v1.5-7b)
- [技术文档（Hugging Face LLaVA）](https://huggingface.co/docs/transformers/model_doc/llava)

## 学习仓库与补充资料

- [LLaVA 官方 README 的数据与训练说明](https://github.com/haotian-liu/LLaVA)
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)

## 读完要能回答

1. LLaVA-1.5 相比初代 LLaVA 改了哪些关键点？
2. MLP projector 相比线性 projector 为什么更好？
3. 学术 VQA 数据对提升能力有什么作用？
4. 输入分辨率提升的收益和代价分别是什么？
5. 如何设计一个公平的 VLM 微调消融实验？

## 机制实验（本地可跑）

在 5090 上用 QLoRA 微调 LLaVA-1.5-7B 到一个窄场景（例如票据字段抽取）。准备 100-300 条测试样本，比较 zero-shot 与微调后的指标、显存和推理延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：LLaVA](../08-llava/README.md) · [下一站：Prismatic VLMs →](../31-prismatic-vlms/README.md)
