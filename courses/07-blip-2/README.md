# 07 · BLIP-2

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models**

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

BLIP-2 用 Q-Former 把冻结的视觉编码器接到冻结的 LLM，是理解“视觉 token 如何进入语言模型”的关键过渡。

## 原始论文

- **标题**：BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models
- **作者**：Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi
- **发表**：ICML 2023（2023）
- **arXiv**：[abs/2301.12597](https://arxiv.org/abs/2301.12597)
- **PDF**：[arxiv.org/pdf/2301.12597](https://arxiv.org/pdf/2301.12597)

## 官方资源

- [官方项目（LAVIS / BLIP-2）](https://github.com/salesforce/LAVIS/tree/main/projects/blip2)
- [技术文档（Hugging Face BLIP-2）](https://huggingface.co/docs/transformers/model_doc/blip-2)
- [官方模型卡](https://huggingface.co/Salesforce/blip2-opt-2.7b)

## 学习仓库与补充资料

- [LAVIS 的训练/推理示例](https://github.com/salesforce/LAVIS)
- [LAVIS / BLIP-2 项目说明](https://github.com/salesforce/LAVIS/tree/main/projects/blip2)

## 读完要能回答

1. 为什么可以冻结图像编码器和 LLM，只训练 Q-Former？
2. Q-Former 中的 learnable queries 是如何与视觉特征交互的？
3. BLIP-2 的两阶段预训练分别训练什么？
4. BLIP-2 与 LLaVA 的视觉-语言连接方式有什么不同？
5. 视觉 token 数量如何影响显存和推理速度？

## 机制实验（本地可跑）

跑 BLIP-2 推理，记录视觉 query 数量和输入 LLM 的 token 数量；用 50-100 条样本比较 BLIP-2 与 CLIP 在 caption、VQA、检索任务上的适用边界。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：BLIP](../06-blip/README.md) · [下一站：Flamingo →](../27-flamingo/README.md)
