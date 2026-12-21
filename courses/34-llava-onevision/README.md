# 34 · LLaVA-OneVision

> P2 · 设计与训练配方　｜　原始论文：**LLaVA-OneVision: Easy Visual Task Transfer**

> **提示**：LLaVA-OneVision 的训练管线在 LLaVA-NeXT 仓库中已标记为 legacy；新训练管线可继续关注 LMMs-Engine。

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

LLaVA-OneVision 用一个模型统一单图、多图和视频任务，重点看 AnyRes 输入、视觉 token 组织和跨任务迁移。

## 原始论文

- **标题**：LLaVA-OneVision: Easy Visual Task Transfer
- **作者**：Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Yanwei Li, Ziwei Liu, Chunyuan Li
- **发表**：arXiv 2024 / 技术报告（2024）
- **arXiv**：[abs/2408.03326](https://arxiv.org/abs/2408.03326)
- **PDF**：[arxiv.org/pdf/2408.03326](https://arxiv.org/pdf/2408.03326)

## 官方资源

- [官方代码（LLaVA-VL/LLaVA-NeXT）](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [官方项目页](https://llava-onevision.lmms-lab.com/)
- [官方权重（0.5B）](https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov)
- [官方权重（7B）](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov)

## 学习仓库与补充资料

- [LLaVA-NeXT 官方仓库](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [0.5B 模型卡](https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov)

## 读完要能回答

1. AnyRes 如何把不同长宽比的图像切成多个子图？
2. 子图 token 与全局缩略图 token 如何拼接？
3. 同一个模型如何服务单图、多图和视频？
4. 视觉 token 预算在任务之间如何分配？
5. OneVision 的迁移实验说明了什么？

## RTX 5090 实践任务

实现 AnyRes：对 CIFAR-10 图像做多尺度/网格切分与全局缩略图拼接，检查 token 数变化和 projector 输入 shape。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Cambrian-1](../33-cambrian-1/README.md) · [下一站：Molmo & PixMo →](../35-molmo/README.md)
