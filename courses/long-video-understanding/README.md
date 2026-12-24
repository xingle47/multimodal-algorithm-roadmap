# V2 · 长视频理解：视觉 token 压缩、时间定位与长上下文

> V · 视频（选修）　｜　选修　｜　主论文：**LongVILA: Scaling Long-Context Visual Language Models for Long Videos**

> **提示**：本课与第 41 课 Video-LLaVA 的关系是“基础视频 VLM → 长视频 token 预算”；不要只调框架的 max_frames 而不分析信息丢失。

## 先修

V1 · 视频时序建模：Tubelet、时空 Attention、VideoMAE、08 · LLaVA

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

长视频的根本矛盾是：想看得更全就要更多帧，更多帧就产生更多视觉 token，最终撞上上下文和显存。长视频算法就是围绕采样、token 压缩、时序位置、memory 和评测的一揽子设计。

## 原始论文

- **标题**：LongVILA: Scaling Long-Context Visual Language Models for Long Videos
- **作者**：Yukang Chen, Fuzhao Xue 等（NVIDIA 等）
- **发表**：arXiv 2024（2024）
- **arXiv**：[abs/2408.10188](https://arxiv.org/abs/2408.10188)
- **PDF**：[arxiv.org/pdf/2408.10188](https://arxiv.org/pdf/2408.10188)

## 扩展论文

- [Video-LLaVA: Learning United Visual Representation by Alignment Before Projection (2311.10122)](https://arxiv.org/abs/2311.10122)
- [LongVA: Long Context Transfer from Language to Vision (2406.16852)](https://arxiv.org/abs/2406.16852)
- [Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis (2405.21075)](https://arxiv.org/abs/2405.21075)
- [LongVideoBench: A Benchmark for Long-context Interleaved Video-Language Understanding (2406.16858)](https://arxiv.org/abs/2406.16858)
- [LongVILA: Scaling Long-Context Visual Language Models for Long Videos (2408.10188)](https://arxiv.org/abs/2408.10188)
- [Qwen2.5-VL Technical Report (2502.13923)](https://arxiv.org/abs/2502.13923)

## 官方资源

- [LongVILA 官方仓库](https://github.com/NVlabs/LongVILA)
- [LongVA 官方仓库](https://github.com/EvolvingLMMs-Lab/LongVA)

## 学习仓库与补充资料

- [Video-LLaVA（第 41 课）](../41-video-llava/README.md)
- [Qwen2.5-VL 官方仓库](https://github.com/QwenLM/Qwen2.5-VL)
- [Video-MME](https://github.com/MME-Benchmarks/Video-MME)

## 读完要能回答

1. 长视频的视觉 token 数由哪些变量决定？如何估算显存和上下文长度？
2. 帧采样、token pooling、query-based compression 分别丢失什么信息？
3. 为什么“找一帧里的物体”和“跨长时间比较/因果”需要不同的 token 预算？
4. 时间位置编码/绝对时间 token 如何表示长视频中的时间？
5. 长上下文评测为什么要包含 needle-in-video、时序定位、因果推理和全局摘要？
6. 长视频 token 压缩后，怎样判断是“没看到”还是“看到了但没推理出来”？

## 机制实验（本地可跑）

实现视频 token 压缩器：均匀采样 vs 关键帧、空间 pooling、时间池化、query/Perceiver 压缩；做一个合成的长视频 QA 数据集（隐藏目标/时间顺序/首尾事件），比较不同 token 预算下的准确率、显存和延迟。实现 streaming memory 的简单摘要更新。

## 真实任务（作品集）

用 Qwen2.5-VL-7B 或 LongVILA 在 Video-MME/LongVideoBench 中抽 50 条，比较 8/32/128 帧、token 压缩开关和不同 max context；报告准确率、视觉 token 数、p95 延迟和失败类型。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Video-LLaVA](../41-video-llava/README.md) · [下一站：检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用 →](../multimodal-retrieval/README.md)
