# 32 · What Matters When Building VLMs

> M2 · VLM 架构与训练　｜　必修　｜　主论文：**What matters when building vision-language models?**

> **提示**：这篇论文没有独立 GitHub 仓库，官方实现和权重通过 Hugging Face Transformers / Idefics2 发布。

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

这是 Idefics2 的“配方论文”：系统讨论冻结/解冻、视觉-语言融合方式、分辨率、数据配比和训练策略，答案对工程决策非常实用。

## 原始论文

- **标题**：What matters when building vision-language models?
- **作者**：Hugo Laurençon, Léo Tronchon, Matthieu Cord, Victor Sanh
- **发表**：NeurIPS 2024（2024）
- **arXiv**：[abs/2405.02246](https://arxiv.org/abs/2405.02246)
- **PDF**：[arxiv.org/pdf/2405.02246](https://arxiv.org/pdf/2405.02246)

## 官方资源

- [官方技术文档（Hugging Face Idefics2）](https://huggingface.co/docs/transformers/en/model_doc/idefics2)
- [官方权重（Idefics2-8B）](https://huggingface.co/HuggingFaceM4/idefics2-8b)
- [官方代码路径（Transformers Idefics2）](https://github.com/huggingface/transformers/tree/main/src/transformers/models/idefics2)

## 学习仓库与补充资料

- [Hugging Face Idefics2 文档](https://huggingface.co/docs/transformers/en/model_doc/idefics2)
- [Idefics2 模型卡](https://huggingface.co/HuggingFaceM4/idefics2-8b)

## 读完要能回答

1. Idefics2 在视觉编码器、连接器和语言模型上做了哪些选择？
2. 为什么“全自回归 + LoRA”可能优于复杂的交叉注意力结构？
3. 视觉 token 数量与 OCR/文档能力是什么关系？
4. 训练数据质量和数据配比比单纯扩大模型更重要的依据是什么？
5. 论文里的哪些结论迁移到自己的项目时要重新验证？

## 机制实验（本地可跑）

实现两种最小的视觉-语言融合方式：cross-attention 和 token-concatenation；在同一组 CIFAR-10 图像/文本上对比参数量、token 数、loss 与冻结/解冻策略。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Prismatic VLMs](../31-prismatic-vlms/README.md) · [下一站：LLaVA-OneVision →](../34-llava-onevision/README.md)
