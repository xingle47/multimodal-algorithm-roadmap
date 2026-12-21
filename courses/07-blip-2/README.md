# 07 · BLIP-2

> P1 · 跨模态基础　｜　原始论文：**BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models**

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

## RTX 5090 实践任务

跑 BLIP-2 推理，记录视觉 query 数量和输入 LLM 的 token 数量；用 50-100 条样本比较 BLIP-2 与 CLIP 在 caption、VQA、检索任务上的适用边界。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：BLIP](../06-blip/README.md) · [下一站：LLaVA →](../08-llava/README.md)
