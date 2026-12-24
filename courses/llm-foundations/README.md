# L1 · LLM 组件：Tokenizer、归一化、激活与解码

> L · LLM 基础　｜　必修　｜　主论文：**LLaMA: Open and Efficient Foundation Language Models**

> **提示**：本课不重新教 attention 的公式；先用 01-transformer 打下 attention 基础，或在诊断通过后把 01 当作前置读。

## 先修

P0.1 · 基础诊断（数学·PyTorch·评测）

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

现代 VLM 的语言塔不是“黑盒 Transformer”。你需要知道 tokenizer 怎样切词、RMSNorm/SwiGLU/残差如何工作、词表与输出层如何共享，以及解码时 temperature/top-k/top-p 如何改变输出。

## 原始论文

- **标题**：LLaMA: Open and Efficient Foundation Language Models
- **作者**：Hugo Touvron 等（Meta AI）
- **发表**：arXiv 技术报告（2023）
- **arXiv**：[abs/2302.13971](https://arxiv.org/abs/2302.13971)
- **PDF**：[arxiv.org/pdf/2302.13971](https://arxiv.org/pdf/2302.13971)

## 扩展论文

- [BPE: Neural Machine Translation of Rare Words with Subword Units (1508.07909)](https://arxiv.org/abs/1508.07909)
- [Root Mean Square Layer Normalization (1910.07467)](https://arxiv.org/abs/1910.07467)
- [GLU Variants Improve Transformer (2002.05202)](https://arxiv.org/abs/2002.05202)
- [On Layer Normalization in the Transformer Architecture (2002.04745)](https://arxiv.org/abs/2002.04745)
- [SentencePiece: A simple and language independent subword tokenizer (1808.06226)](https://arxiv.org/abs/1808.06226)

## 官方资源

- [LLaMA 官方仓库](https://github.com/facebookresearch/llama)
- [Hugging Face Llama 文档](https://huggingface.co/docs/transformers/model_doc/llama)

## 学习仓库与补充资料

- [Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [Karpathy: minbpe（BPE 从零实现）](https://github.com/karpathy/minbpe)
- [Hugging Face: 文本生成策略](https://huggingface.co/docs/transformers/generation_strategies)

## 读完要能回答

1. BPE、WordPiece、SentencePiece Unigram 在切词和词表构建上有什么不同？
2. LayerNorm 和 RMSNorm 的区别是什么？Pre-LN 为什么训练更深？
3. SwiGLU 相比 ReLU/GELU FFN 多参数在哪里，为什么常用？
4. 输入 embedding 和输出 lm_head 为什么要/不要共享权重？
5. temperature、top-k、top-p 分别怎样改变概率分布？
6. 特殊 token（BOS/EOS/PAD/图像 token）怎样进入 tokenizer 和 embedding？

## 机制实验（本地可跑）

在 impl/ 中从零实现 BPE 的合并过程、RMSNorm、SwiGLU FFN、一个因果 self-attention block 和 top-k/top-p 采样；用 Tiny Shakespeare 训练一个 1-2M 参数的小模型，对比 AdamW 下 LayerNorm+SwiGLU 与基础 FFN 的 loss 和参数量。

## 真实任务（作品集）

加载一个小型 Llama/Qwen 模型，打印 tokenizer 词表、special tokens、RMSNorm/SwiGLU 层结构和参数占比；用不同 temperature/top-p 各生成 20 条输出，记录重复率、长度和延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Transformer](../01-transformer/README.md) · [下一站：位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE →](../llm-position-encoding/README.md)
