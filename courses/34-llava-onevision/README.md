# 34 · LLaVA-OneVision

> M2 · VLM 架构与训练　｜　必修　｜　主论文：**LLaVA-OneVision: Easy Visual Task Transfer**

> **提示**：LLaVA-OneVision 的训练管线在 LLaVA-NeXT 仓库中已标记为 legacy；新训练管线可继续关注 LMMs-Engine。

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

## 机制实验（本地可跑）

实现 AnyRes：对 CIFAR-10 图像做多尺度/网格切分与全局缩略图拼接，检查 token 数变化和 projector 输入 shape。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：What Matters When Building VLMs](../32-what-matters-vlm/README.md) · [下一站：多模态数据工程：过滤、去重、配比与许可 →](../multimodal-data/README.md)
