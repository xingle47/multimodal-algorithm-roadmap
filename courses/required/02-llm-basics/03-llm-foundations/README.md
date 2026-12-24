# 03 · LLM 组件：Tokenizer、归一化、激活与解码

> L · LLM 基础　｜　必修　｜　主论文：**LLaMA: Open and Efficient Foundation Language Models**

> **提示**：本课不重新教 attention 的公式；先用第 02 课 Transformer 打下 attention 基础，或在诊断通过后把第 02 课当作前置读。

## 先修

01 · 基础诊断（数学·PyTorch·评测）

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

现代 VLM 的语言塔不是“黑盒 Transformer”。你需要知道 tokenizer 怎样切词、RMSNorm/SwiGLU/残差如何工作、词表与输出层如何共享，以及解码时 temperature/top-k/top-p 如何改变输出。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

现代 VLM 的语言塔不是“黑盒 Transformer”。本课把几个看起来零碎、实际决定模型能力和训练稳定性的组件拆开：BPE 怎样把文本切成子词、RMSNorm 与 LayerNorm 差在哪、SwiGLU 为什么常见、输入 embedding 与输出 lm_head 为什么可以共享权重、解码时 temperature/top-k/top-p 怎样改变分布。`impl/core.py` 从零实现 BPE 合并、RMSNorm、SwiGLU、因果注意力、Pre-LN block 和采样，并训练一个 1–2M 参数的字符级小模型做对照。学完应能回答 README 的六个问题，且能把每个组件对应到张量形状。

## 2. 前置知识

需要 01 课的概率/梯度基础和 02 课的注意力、残差、LayerNorm。具体包括：softmax、交叉熵、矩阵乘法、`nn.Module` 与 autograd。BPE 部分需要一点正则表达式和计数概念；采样部分需要知道概率分布和累积分布。若对 Transformer 的 $Q/K/V$ 还不熟，先回看 02 课。

## 3. 核心概念与公式

**Tokenizer。** BPE 从字符开始：先把文本预切成单词、数字、空白和标点，统计每个词型；再统计所有相邻符号对的加权频次，反复合并最高频的一对，直到达到指定次数或频次小于 2。编码时按训练得到的合并顺序应用规则，解码时直接把符号拼回。词表大小由字符集加合并产物构成。WordPiece 也做子词合并，但选择合并的依据更偏向语言模型似然，并用 `##` 表示词中片段；SentencePiece Unigram 把文本视为原始字符流，用概率模型在多个候选切分中选择整体概率较高的那个，不依赖预分词。三者的核心差别在“候选切分如何产生、按什么准则选”，不是只有名字不同。

**归一化。** LayerNorm 对每个 token 的特征维做中心化和缩放：$y=\gamma\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta$，其中均值 $\mu$ 和方差 $\sigma^2$ 都在最后一维上统计。RMSNorm 不减均值，只除以均方根：$\mathrm{RMS}(x)=\sqrt{\mathrm{mean}(x^2)+\varepsilon}$，$y=\gamma x/\mathrm{RMS}(x)$。它少了 $\mu$ 和 $\beta$，参数更少、计算更省，但保留了逐通道缩放。Pre-LN 把归一化放在子层之前：$x\leftarrow x+\mathrm{Attn}(\mathrm{LN}(x))$，$x\leftarrow x+\mathrm{FFN}(\mathrm{LN}(x))$；这样残差支路保持恒等，梯度更容易回传，深层训练更稳定。最终还要一个输出 LayerNorm。

**FFN。** ReLU FFN：$\mathrm{FFN}(x)=W_2\mathrm{ReLU}(W_1x)$，两个矩阵。SwiGLU：$\mathrm{SwiGLU}(x)=W_2(\mathrm{SiLU}(W_1x)\odot W_3x)$，其中 $\mathrm{SiLU}(z)=z\cdot\mathrm{sigmoid}(z)$，$\odot$ 是逐元素乘；它有三个矩阵，多出的门控分支提供更强的非线性。为对齐参数量，SwiGLU 的隐藏层通常取比 $4C$ 小一些，常见约 $8C/3$；不能只按表面宽度比较。

**权重共享。** 输入 embedding 是查表矩阵 $E\in\mathbb{R}^{V\times C}$，输出 lm_head 是 $W\in\mathbb{R}^{V\times C}$；共享即令 $W=E$。好处是省下 $V\times C$ 个参数，并让输入/输出语义空间一致；风险是两者需求未必相同，某些任务或小词表下不共享可能更灵活。本实现选择共享。

**解码。** 给定 logits $z$，温度 $\tau$ 后概率为 $\mathrm{softmax}(z/\tau)$。$\tau$ 越小分布越尖、越确定；$\tau$ 越大越平坦、越随机。top-k 只保留概率最高的 $k$ 个 token 后重新归一化；top-p（nucleus）按概率从大到小累加，保留累计刚达到 $p$ 的最小集合，再归一化。两者都改变采样分布，不是重新训练模型；top-p 的候选数是动态的，top-k 是固定的。

## 4. 模型结构 / 算法流程与数据流

`bpe_pretokenize` 用正则切成空白、字母、数字和单字符标点；`bpe_train` 返回合并表和词表；`bpe_encode` 对每个预切词依次应用合并；`bpe_decode` 直接拼接。`RMSNorm.forward` 对 $(B,T,C)$ 的最后一维求均方，再乘以可学习 weight。`SwiGLU` 与 `ReLUFFN` 都是 $C\to\text{hidden}\to C$，前者有三个线性层，后者两个。`CausalSelfAttention` 做 $(B,T,C)\to(B,H,T,D)$ 的 $Q/K/V$、下三角 mask、softmax、加权求和并合并头，同时返回注意力权重。`Block` 先 `norm1` 再注意力、加残差，再 `norm2` 再 FFN、加残差。`TinyLM` 含 token embedding、可学习位置 embedding、4 个 block、final norm 和共享 lm_head，输入 $(B,T)$ 输出 $(B,T,V)$ logits。`sampling_probs` 处理一维 logits，最终 `generate` 以 batch=1 自回归生成并截断到 max_len。`total_params` 统计所有参数。

## 5. 训练目标与推理流程

训练目标是字符级 next-token 交叉熵：给定前缀预测下一个字符，logits 形状 $(B,T,V)$，目标 $(B,T)$。实验比较三种配置：LN+ReLU、LN+SwiGLU、RMS+SwiGLU，参数量都在 1.06M 左右（实际输出 1,060,928、1,060,928、1,059,344），用相同的 60 步训练。实际结果中三者训练损失都从约 4.05 降到约 2.67，验证损失在 2.59–2.63 之间，生成了 60 个字符的短文本。这个 mini 实验只用于检查组件和对照逻辑，不能据一次 toy 结果断言 SwiGLU 或 RMSNorm 更好。BPE 实验中 200 次合并得到 258 的词表，2000 字符编码成 1150 token，压缩率 0.575，且 roundtrip 为真，说明编码可逆。采样探针显示：$T=1$ 时 top1 概率 0.602、熵 1.170；$T=0.5$ 时 top1 0.860、熵 0.491；$T=2$ 时 top1 0.370、熵 1.675；top-k=3 和 top-p=0.9 都保留了 3 个候选。RMSNorm 探针的 token 均值约 -0.1304，LayerNorm 则为 0.0000，直观体现“是否减均值”的差别。

## 6. 关键设计取舍与常见误区

第一，BPE 的合并次数直接决定词表大小：词表太小切得碎、序列长；太大则 embedding 和 lm_head 参数变多，稀疏 token 难训练。第二，预分词规则会影响最终 token，空白和标点的处理方式要支持可逆。第三，特殊 token（BOS/EOS/PAD/图像 token）应该显式加入 tokenizer 并分配到 embedding 行，不能靠字符串拼接；多模态模型还要为视觉 token 预留位置和 embedding。第四，RMSNorm 不中心化不等于“没有归一化”，它仍控制尺度；Pre-LN 的残差直连是训练深层网络的关键，不要误把 LN 加在残差之后。第五，SwiGLU 多一个矩阵，参数和显存更高，比较时要在相同参数量下进行。第六，权重共享不是无条件更好，需检查词表大小和输入/输出分布。第七，温度、top-k、top-p 是推理期策略，不会改变模型参数；它们能减少重复或增加多样性，也可能引入错误，不能把某个采样策略的效果当成模型能力。

## 7. 与本课机制实验的对应

本课实验由 `bpe_train/bpe_encode/bpe_decode` 验证 tokenizer 合并与可逆性，由 `RMSNorm`、`SwiGLU`、`ReLUFFN` 验证组件，由 `CausalSelfAttention`、`Block`、`TinyLM` 串起语言模型，由 `sampling_probs`、`sample_token`、`generate` 验证解码。`run.py` 打印 BPE 合并样例、词表与压缩率，做 Norm 探针，再对比三种 block 变体的 loss、验证损失和参数量，最后生成文本。结果中的数值如 BPE roundtrip 为真、RMSNorm token 均值为负、top-k/top-p 候选数、采样熵和变体 loss，都可以在 `impl/results.md` 中复现。README 的真实任务更进一步：加载小型 Llama/Qwen，打印词表、special tokens、RMSNorm/SwiGLU 层结构和参数占比，并在不同温度/top-p 下各生成 20 条，记录重复率、长度和延迟；这一步能把 toy 组件和真实模型对上。

## 8. 自测与论文阅读提示

先回答 README 的六个问题：BPE/WordPiece/Unigram 的切词与词表构建差异、LayerNorm 与 RMSNorm、Pre-LN、SwiGLU 参数、权重共享、三种解码参数，以及特殊 token 的进入方式。读主论文《LLaMA: Open and Efficient Foundation Language Models》（arXiv:2302.13971）时关注 tokenizer、RMSNorm、SwiGLU 和训练稳定性，再读 BPE（arXiv:1508.07909）、RMSNorm（arXiv:1910.07467）、GLU Variants（arXiv:2002.05202）和 Pre-LN（arXiv:2002.04745）。读完后对照 `impl/core.py` 回答“哪个矩阵形状对应哪个公式”，并做一个小实验：只改 temperature 或 top-k，观察生成文本的重复率与多样性。注意 toy 结果只说明机制方向，不能写成论文复现。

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

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：02 · Transformer](../02-transformer/README.md) · [下一站：04 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE →](../04-llm-position-encoding/README.md)
