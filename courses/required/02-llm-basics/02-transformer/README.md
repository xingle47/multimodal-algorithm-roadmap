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
- [原始论文详解](paper/README.md)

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Attention Is All You Need
- 作者：Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
- 发表：NeurIPS 2017（2017）
- arXiv：<https://arxiv.org/abs/1706.03762>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

论文发表前，序列转导任务的主流模型是循环神经网络及其门控变体，尤其是 LSTM 和 GRU，通常再配上注意力机制。RNN 沿时间步递归地更新隐藏状态：第 $t$ 步的计算依赖第 $t-1$ 步，因此训练难以沿序列方向并行，长序列还会带来梯度传播和内存访问上的困难。卷积网络虽然可以在一定程度上并行，但要覆盖长距离依赖就需要叠加很多层，或者使用较大的卷积核。注意力机制能够直接建立任意两个位置之间的联系，却长期被视为循环编码器—解码器结构上的附加组件，而不是独立搭建整张网络的基础。

论文要解决的问题是：能否完全去掉循环和卷积，只依靠注意力来构造序列转导模型？这要求同时处理几个相互关联的难点。首先，自注意力本身不包含顺序信息，必须显式地加入位置表示。其次，训练和推理需要面对不同长度的序列，解码时既不能看到未来的 token，也不能把填充位置当作有效上下文。再次，注意力需要在多个表示子空间中工作，否则不同位置之间的匹配模式会过于单一。最后，模型必须在机器翻译等任务上用可控的训练成本取得有竞争力的质量。作者希望给出一个结构简单、可以高度并行、训练成本更低，同时保持或超过当时最好翻译结果的架构。

论文的标题“Attention Is All You Need”直接回应了这个问题：不是把注意力加到循环网络上，而是让注意力成为序列建模的核心计算。论文以 WMT 2014 英语到德语、英语到法语机器翻译为主要任务，将新的 encoder—decoder 架构命名为 Transformer。

### 2. 核心贡献

第一，论文提出 Transformer，一种完全基于注意力的序列转导架构。编码器和解码器都由重复的注意力子层与前馈子层堆叠而成，不使用循环连接，也不使用卷积核。这样，同一层内不同位置的计算可以在训练时并行执行，序列长度不再直接决定时间步的递归深度。

第二，论文定义了缩放点积注意力。给定查询 $Q$、键 $K$ 和值 $V$，注意力通过对 $Q$ 与 $K$ 的相似度做 softmax 再对 $V$ 加权求和，并除以 $\sqrt{d_k}$ 控制点积的数值尺度。这个操作可以写成矩阵形式，便于在现代加速器上批量计算，也为理解注意力为什么再除以 $\sqrt{d_k}$ 提供了理论解释。

第三，论文提出多头注意力。它把 $d_{\text{model}}$ 维表示投影成多个较小的子空间，每个头独立计算注意力，再拼接并投影回原维度。与只做一次注意力相比，多头允许模型同时学习不同的对齐模式或语义关系，而不是把所有匹配都压进一个权重分布。

第四，论文给出了一套完整的序列建模组件组合：编码器和解码器中的残差连接与层归一化、逐位置前馈网络、正弦位置编码、共享的输入输出嵌入、训练时的标签平滑，以及解码时的 mask、beam search 等。它们并非各自孤立，而是共同回答“如何把纯注意力网络训练成可用的翻译模型”。

第五，论文在 WMT 2014 英语—德语和英语—法语任务上报告了当时最好的 BLEU 结果，并展示了更低的训练成本。论文还通过消融分析了头数、键维度、模型宽度、dropout、位置编码和学习率调度等因素，证明了 Transformer 并不是只在单一配置下成立的经验技巧。

### 3. 方法与结构

Transformer 采用 encoder—decoder 结构。编码器由 $N$ 个相同层堆叠，每层包含多头自注意力和逐位置前馈网络；解码器同样由 $N$ 层堆叠，但每层依次包含带因果 mask 的自注意力、对编码器输出的交叉注意力和前馈网络。以论文的基础配置为例，编码器和解码器各有 $N=6$ 层，$d_{\text{model}}=512$，前馈网络内部维度为 2048，注意力有 8 个头，每个头的键和值维度满足 $d_k=d_v=d_{\text{model}}/h=64$，dropout 为 0.1。较大的模型把宽度、前馈维度和头数继续放大，层数仍为 6。

注意力的核心是缩放点积：

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V.
$$

这里 $Q\in\mathbb{R}^{n_q\times d_k}$、$K\in\mathbb{R}^{n_k\times d_k}$、$V\in\mathbb{R}^{n_k\times d_v}$，输出形状为 $n_q\times d_v$。除以 $\sqrt{d_k}$ 的原因可以从方差看出：若查询和键的各分量近似独立、均值为 0、方差为 1，那么长度为 $d_k$ 的点积方差约为 $d_k$；数值随维度增大后，softmax 容易落入饱和区，梯度变小。缩放使 logits 的尺度大致保持稳定。

多头注意力进一步把表示分成 $h$ 个并行子空间：

$$
\mathrm{MultiHead}(X,X,X)
=\mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)W^{O},
$$

$$
\mathrm{head}_i=\mathrm{Attention}\left(XW_i^{Q},XW_i^{K},XW_i^{V}\right).
$$

在编码器的自注意力中，查询、键和值都来自上一层表示；在解码器的交叉注意力中，查询来自解码器，键和值来自编码器输出；在解码器的因果自注意力中，三者来自解码器但只能看到当前位置及之前的位置。每个子层外面都有残差连接和层归一化。论文原始写法是

$$
x=\mathrm{LayerNorm}\left(x+\mathrm{Sublayer}(x)\right),
$$

即先做子层再相加并归一化；这与后续许多实现采用的 pre-norm 写法不同。每层还有逐位置前馈网络，基础配置中可写成

$$
\mathrm{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2,
$$

它只对每个位置独立地做两层变换，不混合不同位置的信息，因此与注意力的“跨位置混合”形成互补。

由于自注意力对位置没有内在顺序感，论文在输入嵌入上加入固定的正弦位置编码。对位置 $pos$ 和维度索引 $i$，偶数和奇数维分别为

$$
PE_{(pos,2i)}=\sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right),
\qquad
PE_{(pos,2i+1)}=\cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right).
$$

这种编码不使用可训练参数，不同频率的正弦波可以表示相对位移；论文也尝试了可学习的位置嵌入，并报告两者在翻译质量上接近。输入词嵌入还会乘以 $\sqrt{d_{\text{model}}}$，并与输出层共享权重，以减小词表相关参数并稳定训练。

数据流可以概括如下：源序列 token 先查词表得到嵌入，加上位置编码，进入 $N$ 层编码器，每层更新全部源位置的表示。解码器输入是已经生成的目标前缀，先查嵌入并加上位置编码，再经过因果自注意力和对编码器输出的交叉注意力。解码器最后一层表示经过线性层和 softmax，得到下一个 token 的概率分布。训练时整段目标序列可以并行输入，只需用上三角 mask 屏蔽未来位置；推理时逐个 token 生成，当前步的查询与此前位置交互。

Mask 是结构约束而非普通的数值细节。因果 mask 将注意力矩阵中“当前位置之后”的区域置为负无穷，softmax 后这些位置的概率为零；填充 mask 则用于屏蔽 batch 中补齐的短序列位置。两者方向不同，但都必须在 softmax 之前加到注意力 logits 上，否则权重无法被正确消除。

### 4. 数据、训练与实验设置

训练数据是 WMT 2014 英语—德语和英语—法语翻译语料。英语—德语约有 450 万句对，论文使用字节对编码（BPE）构造约 37,000 个共享词表；英语—法语约有 3600 万句对，使用约 32,000 个 word-piece 词表。训练按含源端和目标端 token 的批量计数，每批约 25,000 个源 token 与 25,000 个目标 token，并根据序列长度动态组成 batch。这样的设置让不同长度的句子都能充分利用显存，同时保持每步 token 数相对稳定。

优化器为 Adam，动量参数取 $\beta_1=0.9$、$\beta_2=0.98$，数值稳定项取 $\epsilon=10^{-9}$。学习率采用带 warmup 的调度：先用固定步数线性增加，再按步数的平方根倒数衰减。基础模型训练约 10 万步，在 8 块 P100 GPU 上约需 12 小时；较大的模型训练约 30 万步，约需 3.5 天。基础模型约有 6500 万参数，较大模型约有 2.13 亿参数。较大配置把 $d_{\text{model}}$ 提高到 1024，前馈网络内部维度提高到 4096，头数提高到 16，并将 dropout 增加到 0.3，以缓解过拟合。

正则化包括两项重要设置。第一，每个子层、注意力权重和位置嵌入等位置使用 dropout；基础模型为 0.1，较大模型为 0.3。第二，训练目标使用标签平滑，平滑系数为 0.1。标签平滑把原本的 one-hot 目标改成“正确类别为 $1-\varepsilon_{ls}$，其他类别均分 $\varepsilon_{ls}$”的分布，虽然交叉熵不再严格对应真实标签的负对数似然，但能降低模型对训练标签过度自信，改善泛化。解码时使用 beam search，基础模型使用宽束搜索并配合长度惩罚，具体长度惩罚和目标长度上限在两种翻译任务中做了设置。评估指标是 token 级 BLEU，并与 GNMT、ConvS2S、ByteNet 等当时的序列转导模型，以及此前使用 RNNSearch 或注意力机制的系统进行比较；同时比较了训练成本，而不只比较 BLEU。

除机器翻译外，论文还在一项英语成分句法分析任务上测试了 Transformer 的通用性。该实验使用 Wall Street Journal 的句法树数据，把任务改写为序列到序列的生成问题，采用与小模型相近的配置，并与已有的成分句法模型比较。它说明纯注意力架构并不局限于翻译，但论文的主要实验仍是翻译语料上的质量与训练效率。

消融实验围绕架构可调因素展开。论文比较了单头与多头、不同的头数、不同的键维度、不同的模型宽度、不同的 dropout，以及正弦位置编码和可学习位置编码。还比较了不同的小模型变体，例如缩小前馈维度、增加或减少头数，并在较大模型上验证规模变化的影响。这些消融不是为了寻找一个对所有任务都最优的超参数，而是检查各个组件相对基线的贡献，并确认结论不是由某一个偶然配置造成的。

### 5. 主要结果与证据

在 WMT 2014 英语—德语翻译上，Transformer 的较大模型报告了 28.4 BLEU，比此前最好的结果高出约 2 BLEU，在当时的竞争中取得最优成绩。基础模型报告了 27.3 BLEU，同样已经接近或超过许多较大的循环模型。在英语—法语上，较大模型报告了 41.0 BLEU，而基础模型约为 38.1 BLEU；较大模型在 8 块 P100 上训练 3.5 天，却比当时训练数天甚至数周的模型取得更好的 BLEU。论文据此强调：性能提升并不是简单地用更多参数堆出来，而是并行注意力和整体架构带来的效率与质量共同改善。

论文的第二个重要证据是训练效率。由于同一层内的位置可以并行计算，Transformer 不需要像 RNN 那样逐步展开；注意力矩阵可以通过大规模矩阵乘法实现，硬件利用率更高。论文报告的训练时间是在 8 块 P100 上以约 12 小时训练基础模型、以约 3.5 天训练较大模型。这组比较通常被概括为：Transformer 在更少计算下达到更高翻译质量。需要留意，训练成本和质量都依赖数据规模、模型配置、分词与实现，不能把 12 小时或 3.5 天当作对任意任务的固定承诺。

消融实验给出了几个结构性结论。多头数量较少时，模型只用单一子空间，翻译质量下降，说明多个头确实提供了不同的相似度模式；头数继续增加时收益并非线性增长，需要和 $d_k$、总宽度一起权衡。键维度变化会影响注意力的方差和表达能力；改变 $d_{\text{model}}$ 会同时改变嵌入、注意力和前馈网络容量。dropout 有助于训练，说明在当时的数据规模下正则化是必要的；正弦位置编码与可学习位置编码的结果相近，意味着固定正弦形式并不是成功的前提条件。论文还比较了前馈网络的尺寸等变体，展示基础模型与较大模型之间存在清晰的规模收益。

论文在英语成分句法分析上取得了有竞争力的结果，说明纯注意力架构能够迁移到翻译之外的结构化预测任务。该实验的训练数据规模和任务形式与机器翻译不同，因此它更多地支持“Transformer 是一种通用的序列到序列模块”，而不是证明它在所有自然语言任务上都更优。论文没有进行大规模语言预训练，也没有证明它在长上下文、生成式对话或视觉任务上的表现；这些可能性是在后续工作中逐步展开的。

在效率方面，论文强调可以一次并行计算所有位置的注意力，这对训练至关重要。不过要注意，Transformer 的计算复杂度随序列长度呈二次增长：注意力 logits 矩阵有 $n^2$ 个元素，长序列时显存和时间都会显著增加。论文的翻译句子长度相对可控，因此二次增长没有成为当时的主要瓶颈；当任务转向长文档或多模态长上下文时，这一结构性质会在后面的课程中成为核心议题。

### 6. 局限与影响

论文的局限首先来自注意力的计算代价。单头注意力的分数矩阵形状约为 $n_q\times n_k$，计算 $QK^{\top}$ 的浮点量级为 $n_qn_kd_k$，显存还要保存注意力权重。对于短到中等长度的翻译句子，这种代价可以接受；当序列变长时，$n^2$ 的增长很快超过线性结构。论文没有给出长序列的稀疏注意力或分块算法，后来的工作才逐步发展出更高效的注意力实现。

其次，论文的实验范围主要是机器翻译和一项句法分析任务，模型是一个面向监督学习的 encoder—decoder。它没有在大规模无标注语料上预训练，也没有研究零样本迁移或通用语言理解，更没有涉及视觉 token。论文的较大模型有 2.13 亿参数，训练需要多块 GPU；放到今天的模型规模下，它只是一个起点。位置编码当时是固定正弦形式，模型在训练长度之外的位置泛化能力没有充分探讨。

再次，原始架构采用 post-norm，即先计算子层和残差再归一化。后续实践发现，在很深的网络中 pre-norm 往往更易训练，但这是架构演化，不是论文的原始结论。解码依赖自回归和 beam search，推理无法像训练一样完全并行；解码速度还受序列长度和 beam 宽度影响。训练时的标签平滑和 dropout 也说明模型并不是“纯注意力”就自动稳定，工程细节仍然重要。

尽管有这些限制，论文的影响极其广泛。它确立了缩放点积注意力和多头注意力作为现代模型的基础算子；编码器、解码器及 encoder—decoder 三种组织方式分别被后续的 BERT、GPT 系列和 T5 等模型继承和发展；正弦位置编码、残差连接、层归一化和前馈网络也成为后续 Transformer 的常见词汇。Transformer 的并行训练特性使大规模预训练成为可操作的方向，进而为语言模型、视觉 Transformer 和多模态模型提供了共同骨架。后来的 GQA、FlashAttention、相对位置编码和长上下文方法，大多是在不改变“注意力是核心”的前提下解决论文留下的效率与长度问题。

### 7. 阅读路线与思考题

建议先读第 3.1 节到第 3.3 节，弄清缩放点积注意力、多头注意力和位置编码，再读第 3.4 节到第 3.5 节的编码器与解码器结构以及第 4 节的训练设置。读结构图时，不要只记“六层”，而要把每个子层的输入、输出、残差和归一化位置画出来，并写出张量形状。可以把 `impl/` 中的因果自注意力与 Transformer block 当作对照，但要注意课程实现是 decoder-only 的小模型，位置编码、激活和归一化顺序与论文并不完全相同。读论文时要区分原始架构、后续的 decoder-only 变体和常见的现代实现；课程 README 的扩展资源只作为继续阅读的入口。

带着以下问题阅读会更有效。第一，为什么注意力要除以 $\sqrt{d_k}$，如果不除会发生什么？第二，多头注意力相比单头注意力多出了什么自由度，为什么不能简单地理解为“参数更多”？第三，编码器、解码器中的自注意力和交叉注意力分别从哪里取 $Q$、$K$、$V$？第四，因果 mask 为什么必须在 softmax 之前处理，它和 padding mask 有什么区别？第五，自注意力本身为什么无法知道顺序，正弦位置编码是通过什么性质表示相对位移的？第六，post-norm 与 pre-norm 的差别在哪里，为什么后续深层模型更偏好后者？第七，论文的核心结果证明了哪些内容，又没有证明哪些内容？如果能画出 (batch, 序列长度, 模型维度) 这三个维度在注意力中的变化，并解释二次复杂度的来源，就抓住了这篇论文的主干。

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

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：01 · 基础诊断（数学·PyTorch·评测）](../../01-basic-diagnostics/01-p0-diagnostic/README.md) · [下一站：03 · LLM 组件：Tokenizer、归一化、激活与解码 →](../03-llm-foundations/README.md)
