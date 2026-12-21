# 01 · Transformer

> P1 · 基础　｜　原始论文：**Attention Is All You Need**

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

## RTX 5090 实践任务

不用 nn.MultiheadAttention，手写 scaled dot-product attention 和多头注意力；用它搭一个最小 decoder-only Transformer，在 tiny Shakespeare 上训练并生成文本。把 Q/K/V、mask、位置编码画成一张图。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [下一站：ResNet →](../02-resnet/README.md)
