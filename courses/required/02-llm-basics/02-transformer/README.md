# 02 · Transformer

> L · LLM 基础　｜　必修　｜　主论文：**Attention Is All You Need**

## 先修

无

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

VLM 的语言侧几乎都是 Transformer。不掌握 attention、mask 和位置编码，后面的 VLM 只能停留在调包。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

VLM 的语言侧几乎都是 Transformer。本课不依赖 `nn.MultiheadAttention`，而是手写 scaled dot-product attention 和多头注意力，再搭一个最小 decoder-only Transformer，在 tiny Shakespeare 上做字符级 next-token prediction。核心是理解 attention 在算什么、$Q/K/V$ 与 mask 的形状怎么流转、位置编码如何注入、残差和 LayerNorm 为什么让深层网络可训练，以及生成时如何从 logits 采样。学完应能回答：为什么要除以 $\sqrt{d_k}$、多头解决什么、causal mask 与 padding mask 的区别、正弦与可学习位置编码的取舍、Transformer 相对 RNN 的并行性与复杂度优势。

## 2. 前置知识

需要 01 课的基础：softmax、交叉熵、矩阵乘法、广播、reshape/transpose、反向传播和完整训练循环；会使用 PyTorch 的 `nn.Module`、`nn.Linear`、`nn.Embedding`、`nn.LayerNorm` 和 autograd。知道“token 是整数 id、embedding 是查表”即可。RNN 的递归结构不是必需的，但了解它“按时间步串行”的特点，有助于理解 Transformer 并行的价值。

## 3. 核心概念与公式

输入序列 $X\in\mathbb{R}^{B\times T\times C}$，$B$ 是 batch，$T$ 是上下文长度，$C=d_{\text{model}}$。自注意力先做三个线性投影：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

其中 $W_Q,W_K,W_V\in\mathbb{R}^{C\times C}$。把特征维度拆成 $H$ 个头，每个头维度 $D=C/H$，得到 $Q,K,V\in\mathbb{R}^{B\times H\times T\times D}$。单个头的注意力是

$$
\begin{aligned}
\text{scores}&=\frac{QK^\top}{\sqrt{D}},\quad \text{形状 }(B,H,T,T);\\
A&=\mathrm{softmax}(\text{scores}),\quad \text{形状 }(B,H,T,T);\\
O&=AV,\quad \text{形状 }(B,H,T,D).
\end{aligned}
$$

除以 $\sqrt{D}$ 的原因：若 $q$、$k$ 各分量近似独立、方差为 1，点积的方差约为 $D$，数值会随 $D$ 增大；softmax 的输入幅度太大时会进入饱和区，梯度接近零。除 $\sqrt{D}$ 让方差回到量级 1。

因果 mask 是下三角矩阵：位置 $t$ 只能看 $0,\dots,t$。实现中把上三角设为 $-\infty$，softmax 后这些位置概率为 0。它与 padding mask 不同：后者处理一个 batch 中长度不一致的样本，屏蔽补齐的位置；前者是语言模型的结构约束，防止训练时看到未来。

多头注意力把 $d_{\text{model}}$ 拆成 $H$ 份，每个头学习一种相似度模式，最后拼回 $(B,H,T,D)$ 并做输出投影。所谓“多头”不是简单多加参数，而是让模型在不同子空间里同时关注不同位置或语义关系。

每个 Transformer block 是两个子层：

$$
\begin{aligned}
x&\leftarrow x+\mathrm{Attn}(\mathrm{LayerNorm}(x)),\\
x&\leftarrow x+\mathrm{FFN}(\mathrm{LayerNorm}(x))
\end{aligned}
$$

这是 pre-norm。FFN 通常是两层全连接：$C\to4C\to C$，中间用 GELU 或 ReLU。残差让信息和梯度可以走捷径，LayerNorm 稳定激活分布。位置编码给每个位置注入顺序信息：本实现用固定的正弦/余弦表

$$
\begin{aligned}
\mathrm{PE}(pos,2i)&=\sin\left(\frac{pos}{10000^{2i/C}}\right),\\
\mathrm{PE}(pos,2i+1)&=\cos\left(\frac{pos}{10000^{2i/C}}\right)
\end{aligned}
$$

并把它加到 token embedding 上。self-attention 本身对顺序不敏感，没有位置编码就只能看到“有哪些 token”而不知道“谁在前”。

## 4. 模型结构 / 算法流程与数据流

`build_sinusoidal_positions(max_len,d_model)` 生成形状 $(T,C)$ 的固定表。`CausalSelfAttention.forward` 的流程是：

1. $x$ 形状 $(B,T,C)$，`qkv` 线性层输出 $(B,T,3C)$；
2. `chunk(3)` 得到三个 $(B,T,C)$；
3. 每个用 `view(B,T,H,D).transpose(1,2)` 变成 $(B,H,T,D)$；
4. `scores = q @ k.transpose(-2,-1) / sqrt(D)`，形状 $(B,H,T,T)$；
5. 下三角因果 mask 上三角填 $-\infty$，softmax 得到注意力权重；
6. `attn @ v` 得到 $(B,H,T,D)$，transpose 后 `contiguous().view(B,T,C)` 合并头；
7. 输出投影，形状回到 $(B,T,C)$。

`TransformerBlock.forward` 是 pre-norm 注意力加 pre-norm FFN。`MiniTransformerLM.forward` 依次做 token embedding、加位置编码、堆叠 block、final norm、lm_head。配置 $B=32$、$T=64$、$C=128$、$H=4$、$D=32$、词表 61，logits 形状 $(32,64,61)$，参数量 411,648。`generate` 每次只取最后一个位置的 logits，按温度/top-k 采样并拼回序列。

## 5. 训练目标与推理流程

训练是下一字符预测：输入 $idx$ 形状 $(B,T)$，目标 $y$ 是右移一位的字符，即用位置 $0,\dots,t$ 的 token 预测 $t+1$。logits 经过 reshape 成 $(B\times T,V)$，与 $y$ 展平后算交叉熵。实验中用 AdamW、学习率 $3\times10^{-3}$、500 步，训练损失从 4.3278 降到约 1.56–1.61，验证损失 1.7234。这个任务验证的是核心数据流和训练可行性，不是通用语言能力。具体构造时，通常取长度为 $T+1$ 的窗口，令 x=window[:T]、y=window[1:T+1]，这样位置 $t$ 的标签才是它的下一个字符；每个 batch 独立采样，验证损失使用随机验证 batch 的平均值，而不是只看某一个固定 batch。生成时若序列超过 max_seq_len，就截断到最近的窗口，位置编码从 0 重新编号，与训练时看到的相对结构保持一致。

生成是自回归的：维护当前序列，每次取末尾 max_seq_len 个 token 前向，只取最后位置 logits 除以温度，再 softmax 并用 `multinomial` 采样；若设置 top-k，就只保留概率最高的 $k$ 个并重新归一化，再用 `gather` 取回真实 id。生成阶段用 `no_grad` 关闭梯度，且模型应处于 eval 模式，dropout 才关闭。

## 6. 关键设计取舍与常见误区

第一，attention 计算量是 $\mathcal{O}(T^2D)$，记忆量是 $\mathcal{O}(T^2)$，序列越长越贵；RNN 是 $\mathcal{O}(T)$ 但串行，Transformer 的并行性换来了长度上的代价。第二，causal mask 的上三角必须是 $-\infty$ 而非 $0$，否则 softmax 会把未来位置当作零概率的“可选位置”，语义不同。第三，mask 的布尔方向和 `~` 要小心，`causal` 为 1 表示允许；多加一个 `~` 会把允许和禁止反过来。第四，多头 reshape 时 `view` 要求连续内存，transpose 后要 `contiguous`，否则报错或得到错误结果。第五，正弦位置编码是固定 buffer，不写入 state_dict，但最大长度是硬限制；可学习位置编码更灵活，却无法直接外推超过训练长度。第六，pre-norm 与 post-norm 的残差位置不同；本实现是现代 decoder 常见的 pre-norm，不要把论文原始配方直接套到代码上。第七，dropout 要在 train/eval 间切换正确；训练 loss 下降不代表模型懂了语义，字符级小模型只能学到局部拼写和格式。

## 7. 与本课机制实验的对应

实验入口是 `MiniTransformerLM`：`CausalSelfAttention` 对应 $Q/K/V$、mask、softmax、加权求和，`TransformerBlock` 对应残差、LayerNorm、FFN，`generate` 对应自回归采样。`run.py` 在 tiny Shakespeare 前 80,000 字符上训练，词表 61、参数 411,648，记录 x/y 形状 $(32,64)$、logits 形状 $(32,64,61)$。实际输出中 loss 从 4.3278 下降到约 1.56–1.61，验证损失 1.7234，生成的 240 字符样本能看出人名大写、对话换行和部分英文拼写，但语法和语义很弱。这是小模型、小数据、500 步的预期结果，不是实现错误。`impl/README.md` 还明确写了与论文的差异：论文是 encoder-decoder 翻译模型，本实现是 decoder-only 语言模型；归一化是 pre-norm、激活是 GELU、位置编码是固定正弦，这些差异都应如实记录。

## 8. 自测与论文阅读提示

先合上讲义回答 README 的五个问题，并手算一个 $2\times2$ 注意力矩阵验证 mask 效果。然后读《Attention Is All You Need》（arXiv:1706.03762）的第 3.1–3.3、3.5 节，重点看缩放点积、多头和位置编码的动机；再对照 The Annotated Transformer 的逐行实现。可以做的消融是：去掉 $\sqrt{D}$、去掉 causal mask、把 pre-norm 改成 post-norm，观察 loss 和生成质量。自测时要能解释 `(B,H,T,T)` 每个维度的含义，能说出生成时为什么只取最后位置，以及 `ModuleList` 为什么不能用普通 list 替代。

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

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：01 · 基础诊断（数学·PyTorch·评测）](../../01-basic-diagnostics/01-p0-diagnostic/README.md) · [下一站：03 · LLM 组件：Tokenizer、归一化、激活与解码 →](../03-llm-foundations/README.md)
