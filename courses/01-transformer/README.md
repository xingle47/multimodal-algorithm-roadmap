# 01 · Transformer

> L · LLM 基础　｜　必修　｜　主论文：**Attention Is All You Need**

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

VLM 的语言侧几乎都是 Transformer。不掌握 attention、mask 和位置编码，后面的 VLM 只能停留在调包。

## 原始论文

- **标题**：Attention Is All You Need
- **作者**：Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
- **发表**：NeurIPS 2017（2017）
- **arXiv**：[abs/1706.03762](https://arxiv.org/abs/1706.03762)
- **PDF**：[arxiv.org/pdf/1706.03762](https://arxiv.org/pdf/1706.03762)

## 官方资源

- [原始实现（Tensor2Tensor）](https://github.com/tensorflow/tensor2tensor)
- [官方博客](https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/)
- [技术文档（PyTorch Transformer）](https://pytorch.org/docs/stable/generated/torch.nn.Transformer.html)

## 学习仓库与补充资料

- [The Annotated Transformer（逐行实现）](https://github.com/harvardnlp/annotated-transformer)
- [Karpathy nanoGPT](https://github.com/karpathy/nanoGPT)
- [Karpathy: Neural Networks Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
- [The Illustrated Transformer（图解）](https://jalammar.github.io/illustrated-transformer/)

## 读完要能回答

1. 为什么用 scaled dot-product attention？为什么要除以 √d_k？
2. 多头注意力的“多头”解决了什么问题？
3. causal mask 和 padding mask 分别在什么场景使用？
4. 正弦位置编码和可学习位置编码各自的优缺点是什么？
5. Transformer 相比 RNN 的并行性和复杂度优势在哪里？

## 机制实验（本地可跑）

不用 nn.MultiheadAttention，手写 scaled dot-product attention 和多头注意力；用它搭一个最小 decoder-only Transformer，在 tiny Shakespeare 上训练并生成文本。把 Q/K/V、mask、位置编码画成一张图。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：基础诊断（数学·PyTorch·评测）](../p0-diagnostic/README.md) · [下一站：LLM 组件：Tokenizer、归一化、激活与解码 →](../llm-foundations/README.md)
