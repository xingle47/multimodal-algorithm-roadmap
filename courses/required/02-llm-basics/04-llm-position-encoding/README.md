# 04 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE

> L · LLM 基础　｜　必修　｜　主论文：**RoFormer: Enhanced Transformer with Rotary Position Embedding**

> **提示**：第 46 课 Qwen2-VL 的 M-RoPE 与第 31 课 Qwen2.5-Omni 的 TMRoPE 会复用本课实现。

## 先修

03 · LLM 组件：Tokenizer、归一化、激活与解码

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

位置编码决定模型能否处理长度外推、图像二维位置和视频时间位置。后面 Qwen2-VL 的 M-RoPE、Qwen2.5-Omni 的 TMRoPE 都是 RoPE 的多轴扩展；不懂 RoPE 就只能背名词。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

位置编码决定模型能否处理长度外推、图像二维位置和视频时间位置。后序的 Qwen2-VL 用 M-RoPE、Qwen2.5-Omni 用 TMRoPE，它们都是 RoPE 在多轴上的扩展；如果不懂 RoPE 的内积性质，这些名词只能死记。本课实现并比较 sinusoidal、learned、relative bias、RoPE、ALiBi 和 NoPE 六种方式：在同一小型 decoder-only 模型上训练长度 64，测试长度 64/128/256；手写 `rotate_half`、频率缩放并做单元测试。学完应能回答正弦编码为何能表达相对位移、可学习位置编码的外推问题、RoPE 为何只旋转 $Q/K$、ALiBi 与 RoPE 的假设差异、NoPE 为何可能有效、base/频率/位置插值/NTK/YaRN 各改什么，以及 M-RoPE 的三轴如何从一维扩展。

## 2. 前置知识

需要 03 课的注意力、Pre-LN、tokenizer 和归一化基础，以及 02 课 attention 的 $Q/K/V$ 形状。数学上要熟悉内积、三角函数、复数或二维旋转、广播和矩阵转置。理解“注意力分数是 $Q$ 和 $K$ 的点积”这一点尤其重要，因为 RoPE 的推导只看这一步。

## 3. 核心概念与公式

**Sinusoidal。** 位置编码为

$$
\begin{aligned}
\mathrm{PE}(pos,2i)&=\sin\left(\frac{pos}{10000^{2i/d}}\right),\\
\mathrm{PE}(pos,2i+1)&=\cos\left(\frac{pos}{10000^{2i/d}}\right)
\end{aligned}
$$

其中 $d$ 是特征维、$i$ 是维度索引。对固定的位移 $k$，$\sin(pos+k)$、$\cos(pos+k)$ 可以由 $\sin(pos)$、$\cos(pos)$ 通过一个与 $pos$ 无关的线性旋转矩阵得到；因此不同频率的配对能把相对位移编码为“某种旋转”，使模型更容易关注相对位置。实现中把它乘一个较小 scale 后加到 token embedding 上。公式可以算任意长度，但这只说明“能算出值”，不代表训练范围外的效果一定好。

**Learned absolute。** 训练一个位置表 $E_{\text{pos}}\in\mathbb{R}^{L\times d}$。对训练时出现过的位置，查表即可；超过 $L$ 就没有对应行。本实现故意把越界位置填零，用来展示外推失败，而不是提供一种可用的外推方法。

**RoPE。** 把 head 维度两两配对（本实现按前后两半配对），对位置 $t$ 的特征施加旋转。设旋转角为 $t\theta_i$，则

$$
q'_t=R(t)q,\qquad k'_s=R(s)k
$$

其中 $R$ 是分块的二维旋转矩阵。注意力内积变为 $\langle q'_t,k'_s\rangle=\langle q,R(s-t)k\rangle$（具体顺序取决于旋转方向约定），只依赖相对位移 $s-t$，且旋转保范数。因此 RoPE 不需要额外参数，又能让 $QK$ 内积携带相对位置信息。位置插值就是把位置除以 scale（本实现 `build_rope` 的 `scale` 参数），让更长的序列落在原来见过的角度范围内；base 控制频率随维度衰减的速度；NTK 缩放、YaRN 则是在频率维度上做更精细的插值/缩放，以改善长上下文。这些技术改的是 RoPE 的频率与位置映射，不是增加新的位置表。

**Relative bias 与 ALiBi。** Relative bias 为每个头学习一张按 query-key 距离索引的偏置表，加到 attention logits 上；本实现距离范围限制在 $[-32,32]$，超出截断。ALiBi 不用可学习表，而是用与头相关的斜率 $m_h$ 乘以距离：$\text{score}_{ij}\mathrel{+}=m_h\times(j-i)$，本实现的 slopes 为 $2^{-8h/H}$。对因果注意力，过去的 key 满足 $j\le i$，因此 $j-i\le0$，距离越远惩罚越大；这假设“近处信息更重要”，并能通过线性外推处理更长序列。它与 RoPE 的差别是：RoPE 通过旋转让内积自然依赖相对位置，ALiBi 则直接给 logits 加一个线性距离偏置。

**NoPE。** 不加任何显式位置编码。causal mask 和自回归生成本身提供了“谁在前”的信息，某些 decoder-only 任务中模型仍能学到与顺序有关的模式；但这不等于对所有任务都够用，尤其在需要精确远距离定位时可能变弱。

## 4. 模型结构 / 算法流程与数据流

`build_rope(seq_len, head_dim, base, scale)` 用 `positions=arange(seq_len)/scale` 和 `inv_freq=1/base^{0..head_dim/2}` 生成 angles 形状 $(T,D/2)$，再 `cat([angles,angles])` 得到 $(T,D)$ 的 cos/sin；`rotate_half` 把最后一维前后两半互换、前半取负；`apply_rope(x,cos,sin)=x*cos+rotate_half(x)*sin`。`rope_unit_tests` 检查范数不变、旋转两次等于取负、相对位置内积不随锚点变化、`scale=2` 时偶数位置回到原角度，结果四项都为 True。

在 `CausalAttention` 中，$Q/K/V$ 都从 $(B,T,C)$ 投影为 $(B,H,T,D)$。pos_type 为 rope 时只旋转 $Q$ 和 $K$，cos/sin 以 $[1,1,T,D]$ 广播；relative 时计算 `positions[:,None]-positions[None,:]` 并 clamp，得到每头偏置 $(H,T,T)$；alibi 时计算 `positions[None,:]-positions[:,None]`，乘 slopes；最后统一加因果 mask、softmax、加权 $V$。sinusoidal/learned 的绝对编码则只在 `PositionLM` 输入处加，不进入注意力内部；NoPE 什么也不加。`PosBlock` 是 LayerNorm+注意力、LayerNorm+ReLU FFN 的两层残差结构。`PositionLM` 对六种模式共用同一套 block 和 lm_head 权重，并返回每层注意力权重用于观察。

## 5. 训练目标与推理流程

训练仍是字符级 next-token 交叉熵，训练长度 64、80 步、batch 32，词表 65；然后在长度 64、128、256 上评估。实际结果中（均为 toy 规模，不能当作论文结论）：sinusoidal 的 L64/L128/L256 为 2.6125/2.6760/2.7471；learned 为 2.5517/2.5706/2.5733，但要记住其 128/256 的位置超过训练表后已被填零；relative 为 2.4727/2.4897/2.5097；rope 为 2.3225/2.3468/2.4392；alibi 为 2.3569/2.3311/2.3387；nope 为 2.4868/2.4982/2.5137。RoPE 在 128 长度上的注意力熵为 1.449、平均注意力距离 14.84，与 other 方法的差异体现了训练得到的注意力模式不同。推理时，位置编码要么在输入处加绝对表，要么在注意力里做旋转/加偏置；对超出训练长度的输入，learned 表会失效，其余方法也只是“结构上可计算”，效果仍需验证。

## 6. 关键设计取舍与常见误区

第一，正弦编码“可计算到任意长度”不等于“可外推”；外推是训练分布与位置表示共同决定的。第二，learned 位置表参数少、训练内灵活，但长度受硬限制；不要把“填零”当作正常外推方案。第三，RoPE 只旋转 $Q$ 和 $K$，不旋转 $V$：注意力权重由 $QK$ 决定，$V$ 是需要被加权汇总的内容，旋转 $V$ 会改变输出内容而不改变匹配关系。旋转保范数，因此不会破坏数值尺度；但 head_dim 需要是偶数，或者使用配对处理。第四，位置插值、NTK、YaRN 都在改频率/位置映射；base 不只是“频率参数”，它决定不同维度的波长，也影响长上下文行为。第五，ALiBi 假设近处更重要，若任务需要远距离检索，线性衰减可能不够；RoPE 的相对内积更通用，但同样有外推问题。第六，NoPE 不是“完全没有顺序”，causal mask 提供了顺序约束，但模型仍可能缺少位置相关能力。第七，M-RoPE 把 head 维分成时间、高、宽三组，各自用对应的位置做旋转；扩展时要注意维数分配与各轴位置范围。

## 7. 与本课机制实验的对应

本课代码把六种方案统一在 `PositionLM` 中：绝对编码由 `SinusoidalPosition`/`LearnedPosition` 在输入处完成；`CausalAttention` 根据 pos_type 在 $Q/K$ 上做 RoPE，或在 logits 上加 relative bias/ALiBi；NoPE 不做任何位置处理；`PosBlock` 提供统一的残差结构；`total_params` 统计参数量。`run.py` 先运行 `rope_unit_tests`，四项全部通过；再训练六种模型并打印参数量、训练损失、L64/L128/L256 损失、注意力熵和平均距离。结果中 sinusoidal/learned 参数量 70,720/74,816，relative 71,240（多出偏置表），RoPE/ALiBi/NoPE 均为 70,720，说明 RoPE 和 ALiBi 不增加位置参数、而 learned 和 relative 需要。README 的真实任务是在 Llama/Qwen 中定位 RoPE 的 cos/sin cache 与 $Q/K$ 旋转位置，并比较 $4\text{k}\to8\text{k}$ 的位置插值和 YaRN。

## 8. 自测与论文阅读提示

先回答 README 的七个问题，并动手推导 RoPE 的相对内积：写清旋转矩阵 $R(t)$、分块配对和 $R(t)^\top R(s)$ 的结果。读主论文《RoFormer: Enhanced Transformer with Rotary Position Embedding》（arXiv:2104.09864）时关注旋转位置编码的定义、相对性质、有效性和长度外推实验；再读 ALiBi（arXiv:2108.12409）、Relative Position Representations（arXiv:1803.02155）、Position Interpolation（arXiv:2306.15595）和 YaRN（arXiv:2309.00071），比较它们“改了什么、假设什么”。最后回到 `core.py` 做对照：把 `rotate_half` 换成不旋转的恒等映射，或把 `scale` 改成 $1/2$，观察单元测试与评估长度的变化；注意 toy 结果只用于机制验证，不能声称 SOTA。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：RoFormer: Enhanced Transformer with Rotary Position Embedding
- 作者：Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, Yunfeng Liu
- 发表：arXiv 论文（Neurocomputing 2024）（2021）
- arXiv：<https://arxiv.org/abs/2104.09864>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only llm-position-encoding --papers`）

### 1. 研究背景与问题

Transformer 的自注意力本身对 token 的顺序不敏感。若把输入序列打乱，查询与键的点积结构只由内容决定，模型无法仅凭注意力区分“猫追狗”和“狗追猫”。因此，位置编码是 Transformer 语言建模不可回避的组成部分。到 2021 年前后，常见方案有三类：在输入词嵌入上直接相加固定的正弦/余弦位置向量；相加可学习的绝对位置向量；以及在注意力分数中加入相对位置偏置或可学习的相对位置表示。它们都有效，却各有代价：绝对位置向量与最大长度绑定，外推能力有限；相对位置偏置要引入与距离有关的参数或查表，且通常修改的是 logits，而不是查询与键的表示本身。

论文进一步追问：能否把位置信息直接写进自注意力所依赖的查询—键内积，使内积只通过相对位置感知顺序，同时不增加可学习的位置参数？理想的方案应满足三个性质。第一，查询与键在加入位置信息后，其内积只依赖两个 token 的内容和它们的相对距离，而不是两个绝对位置分别是什么。第二，随着相对距离增大，位置对注意力相关性的影响应自然衰减，这与自然语言中远距离依赖通常变弱的直觉一致。第三，方案应能兼容线性注意力等效率更高的注意力变体，而不只是适用于标准的点积注意力。论文提出 Rotary Position Embedding（RoPE），给出的答案是“旋转”：对查询和键分别施加与绝对位置相关的旋转，旋转后的内积自动只保留相对位移信息。

RoFormer 是采用 RoPE 的 Transformer，而不是一个全新的网络骨架。论文的主要理论对象是位置编码方式，实验则把 RoPE 放进 BERT 式预训练、机器翻译、GLUE 微调、线性注意力模型以及中文长文本任务中，检验它是否比现有的绝对或相对位置方案更好。

### 2. 核心贡献

第一，论文提出 RoPE。它把特征维度分组，每组二维子空间用一个与位置角成正比的旋转矩阵来编码位置；具体位置通过绝对坐标的旋转进入表示，但查询和键点积的结果只依赖相对位置 $m-n$。与“在输入处加上位置向量”不同，RoPE 是在每一层的查询和键投影之后对它们做旋转。

第二，论文给出了完整推导，而不只是实验技巧。它先在一维位置、二维特征的复平面模型中证明旋转形式满足相对位置内积的要求，再把二维结果推广到任意偶数特征维的块对角旋转，并说明展开后的矩阵乘法可以分解成逐元素乘法和一个分量重排，从而避免显式构造稠密的大矩阵。

第三，论文研究了 RoPE 的性质，特别是随相对距离增长的长期衰减上界。它将内积按不同频率的旋转分量展开，指出随着相对距离增大，各项振荡的相位差使相关性受到一个逐渐减小的界约束。论文还讨论了 RoPE 与线性注意力的兼容性：因为位置通过旋转作用于查询和键，而不是在输入端加一个稠密的位置矩阵，它可以被用于线性化注意力的模型。

第四，论文在多个任务族中验证 RoPE。机器翻译实验比较不同位置编码下的 BLEU；预训练语言模型实验把 BERT 的原始正弦位置编码替换为 RoPE，观察 MLM 损失；GLUE 微调用于检验下游理解任务；Performer 实验用于验证线性注意力场景；中文长文本实验进一步考察长文档建模。实验覆盖了标准注意力、线性注意力和长文本三类设置。

第五，论文提供了开源实现，并说明模型已经接入 HuggingFace 的 RoFormer 文档。RoPE 后来成为大量大语言模型的标准位置编码，是这篇论文最直接、最持久的影响。

### 3. 方法与结构

设输入序列第 $m$ 个 token 的嵌入为 $x_m\in\mathbb{R}^{d}$，其中 $d$ 是每个注意力头的特征维。论文希望存在变换 $f_q$ 和 $f_k$，使查询、键的内积满足

$$
\langle f_q(x_m,m),\, f_k(x_n,n)\rangle = g(x_m,x_n,m-n).
$$

右侧只通过相对位置 $m-n$ 依赖位置，不分别依赖 $m$ 和 $n$。如果能做到这一点，注意力分数就自动携带相对位移信息，而不必在输入 embedding 上额外相加位置向量。

先看二维情形。把 $x_m$ 经过线性投影后得到的二维向量看作复数，位置 $m$ 对应旋转角 $m\theta$。令

$$
f_q(x_m,m)=e^{im\theta}W_q x_m,\qquad
f_k(x_n,n)=e^{in\theta}W_k x_n.
$$

则

$$
\langle f_q,f_k\rangle
=\operatorname{Re}\left[(W_qx_m)e^{im\theta}(W_kx_n)^{*}e^{-in\theta}\right]
=\operatorname{Re}\left[(W_qx_m)(W_kx_n)^{*}e^{i(m-n)\theta}\right].
$$

这个内积只依赖 $m-n$：给两个位置同时加上同一个平移量，旋转角的共同因子会乘出来并因共轭而抵消，只有相对角 $e^{i(m-n)\theta}$ 留下。二维旋转矩阵就是

$$
R(p)=
\begin{pmatrix}
\cos p\theta & -\sin p\theta\\
\sin p\theta & \cos p\theta
\end{pmatrix}.
$$

在一般情形下，论文把 $d$ 维特征分成 $d/2$ 对二维子空间，每一对使用不同的频率 $\theta_i$，并对第 $i$ 对施加角度 $p\theta_i$ 的旋转。完整旋转矩阵是块对角的：

$$
R(p)=\bigoplus_{i=1}^{d/2}
\begin{pmatrix}
\cos p\theta_i & -\sin p\theta_i\\
\sin p\theta_i & \cos p\theta_i
\end{pmatrix}.
$$

在 RoFormer 中，通常取 $\theta_i=10000^{-2(i-1)/d}$，不同维度的旋转频率不同；位置越靠后的维度旋转越慢，这与原版正弦位置编码使用多尺度波长的思想相呼应。对查询和键分别施加位置旋转：

$$
q_m=R(m)q,\qquad k_n=R(n)k,
$$

于是

$$
q_m^{\top}k_n
=q^{\top}R(m)^{\top}R(n)k
=q^{\top}R(n-m)k.
$$

最后一步利用旋转矩阵的正交性 $R(m)^{\top}R(n)=R(n-m)$。这个等式就是 RoPE 的核心：相对位置以旋转形式进入点积，绝对位置本身不再单独出现在结果中，而且旋转保范数，因此不会额外改变查询和键的长度尺度。

实现上并不需要构造 $d\times d$ 的块对角矩阵。论文给出了高效展开：把同一组的位置角正余弦预计算为与位置有关的向量，则旋转可以写成逐元素乘法和分量重排的和，

$$
R(p)z=z\odot c(p)+\operatorname{rot}_{90}(z)\odot s(p),
$$

其中 $c(p)$ 和 $s(p)$ 分别由各组的 $\cos(p\theta_i)$、$\sin(p\theta_i)$ 重复到对应维度得到，$\operatorname{rot}_{90}(z)$ 表示在每个二维子空间内旋转 $90^\circ$ 的分量重排。这样每层只需要缓存 $O(d)$ 级别的正余弦因子，对查询和键做逐元素运算，不需要完整的旋转矩阵。实际代码可以用对半交换或交错配对的不同排列实现，二者只差一个固定的维度重排，数学结果等价；关键是旋转方向、频率顺序和位置符号在查询与键之间必须一致。

数据流在注意力层中可以概括为：输入隐藏状态 $X$ 先经过 $W_q$、$W_k$、$W_v$ 得到查询、键和值，然后把查询和键分别乘以位置 $m$、$n$ 对应的旋转矩阵，得到 $q_m$ 和 $k_n$，再计算 $q_m^{\top}k_n$ 除以 $\sqrt{d_k}$、加 mask、softmax，最后对值加权求和。值 $V$ 不施加 RoPE；位置影响的是“哪些位置与哪些位置匹配”，不是直接改写被聚合的内容。多层堆叠时，每一层都使用位置相关的旋转，位置编码不需要像绝对位置嵌入那样只在输入端加一次。

RoPE 与绝对位置编码、相对位置偏置的差别在于作用位置。正弦或可学习绝对位置编码把位置向量加在输入表示 $x_m+p_m$ 上，位置信息随后经过查询、键、值投影混入内容和位置；相对位置偏置则通常在计算完注意力 logits 后加上一个与 $m-n$ 有关的项。RoPE 选择在查询和键的线性投影之后、点积之前做乘性旋转；位置信息不占用额外的加性偏置表，旋转矩阵又具有正交性和复合性，因此兼具绝对角度编码的形式和相对位移解释。

### 4. 数据、训练与实验设置

论文的实验分成五条线，覆盖不同注意力结构和语言数据。机器翻译实验采用 Transformer base 的英德翻译设置，使用约 37,000 词的联合词表，在 WMT 2014 英语—德语任务上比较 RoFormer 与使用正弦位置编码的 Transformer-base 基线，主要指标是 BLEU。训练按标准 Transformer base 和论文实现进行，目的是在受控条件下判断位置编码的改变本身带来什么差异。

预训练语言建模实验用于观察 RoPE 是否能在 BERT 式训练中替代原始正弦位置编码。论文使用 BookCorpus 和英文 Wikipedia 语料，比例为 8:2 划分训练与验证，采用 BERT-base 作为基线模型，用带掩码的语言建模损失作为主要比较指标。具体而言，就是保留 BERT 的掩码位置预测任务，但把原来的绝对正弦位置嵌换成 RoPE，比较训练过程中的 MLM 损失；BERT 与 RoFormer 都在相同设置下训练了 10 万步（batch 64、最大序列长度 512，AdamW 学习率 $10^{-5}$），以尽量让差异归因于位置编码。

GLUE 微调实验检验预训练表示在下游理解任务上的迁移效果。论文选取多个 GLUE 任务，涵盖句子对匹配、情感分类、自然语言推断和语义相似度等类型，包括 MRPC、SST-2、QNLI、STS-B、QQP 和 MNLI 等。实现上，每个任务微调 3 个 epoch，最大序列长度为 512，batch 大小为 32，学习率在 $2\times10^{-5}$ 到 $5\times10^{-5}$ 之间选取；与 BERT 微调的常见做法一样，从多种学习率中选择验证集结果，并以验证集的最佳平均分数作为报告方式。这里要区分预训练阶段的 BookCorpus/Wikipedia 数据和下游 GLUE 任务数据：前者用于通过 MLM 学表示，后者只用于任务微调与评估，不能把两者混在一起当作一个训练集。

Performer 实验是为了验证 RoPE 的“线性注意力兼容性”。Performer 用可分解的线性注意力近似标准 softmax 注意力，以把序列长度的二次开销降下来；如果位置编码是加在输入上的稠密位置向量，线性注意力在按核函数展开时会遇到额外困难。论文将 RoPE 以旋转方式接入 Performer 的查询和键，在 Enwik8 字节级语言建模数据上做预训练语言建模，比较接入 RoPE 与不接入 RoPE 的 Performer 在相同设置下的训练曲线。该实验主要用语言建模损失或相应的压缩质量指标来说明，不应当把它误读为大模型生成任务或长上下文对话任务。

中文实验进一步针对长文本。作者在约 34GB 的中文数据上预训练 RoFormer，数据来自中文 Wikipedia、新闻和论坛；训练分多个阶段进行，不断改变最大输入序列长度和 batch 大小，使模型适应从较短到较长的文档。位置外推和长文本目标的核心检验，是看随着训练中最大序列长度上限提高，模型在长文任务上的表现是否改善。下游选择 CAIL2019-SCM 类案匹配数据集，每条样本是一个案由描述组成的三元组，任务需要区分相似案例；长文档的输入长度可以超过 512 个字符。论文表 3 比较了 BERT、WoBERT、NEZHA 的分词与位置编码类型，下游 CAIL2019-SCM 主要报告与 BERT、WoBERT 对照的验证/测试准确率；NEZHA 并未作为这组下游结果的主要比较对象。这里的 34GB 中文预训练数据和 BookCorpus/Wikipedia 英文预训练数据是不同规模的语料，不能把两者的实验数字直接横向比较。

最后，论文用理论分析解释实验现象：将 RoPE 内积按旋转频率展开，分析相对位置增大时各分量之间的相位关系，给出长距离依赖衰减的上界，并与长文本任务中观察到的位置外推优势联系起来。这个分析说明 RoPE 的性质不是仅靠实验调出来的，而是来自旋转内积的结构；但它仍是关于相关性的界，不是“任何语言任务都更擅长使用长距离信息”的保证。

### 5. 主要结果与证据

机器翻译结果显示，使用 RoPE 的 RoFormer 把 BLEU 从 Transformer-base 的 27.3 提升到 27.5。由于论文要在同一 Transformer 骨架上隔离位置编码的影响，这组结果是 RoPE 最直接的受控证据：训练数据、模型深度、注意力头数和词表基本固定，只有位置处理不同。它说明旋转位置编码可以与传统位置编码一样用于编码器—解码器翻译，并在当时设置下带来质量收益。

预训练语言建模实验显示，在 BERT-base 配置下把绝对正弦位置嵌入替换为 RoPE，模型能够正常收敛，在相同步数下 MLM 损失下降更快、数值更低。这个结果的意义在于鲁棒性：位置编码的改变没有破坏 BERT 的掩码语言建模目标，且模型可以在没有额外位置参数的情况下学习上下文表示。论文还指出，RoPE 与绝对位置编码在“把位置看成一维变量”这一点上相连，但 RoPE 通过旋转使相对位置进入内积，因此更直接地建模了 token 间的相对距离。

GLUE 微调结果显示，在 6 个任务中 RoFormer 有 3 个优于 BERT，其余任务结果有高有低；论文据此认为 RoFormer 能显著改善部分任务，而不是在 GLUE 上全面领先。由于各任务的指标包括 F1、Spearman 相关系数和准确率，数值不能直接相互比较；论文采用多种学习率并报告验证集最佳平均结果，这也会影响单次比较的稳定性。GLUE 这组实验用于检验预训练表示的迁移能力，不能只挑一个最有利的数字代表整体。

在长文本和线性注意力方面，论文的证据更贴近其理论主张。中文预训练阶段，随着最大输入序列长度上限提高，RoFormer 的长文本任务准确率呈上升趋势；在 CAIL2019-SCM 的长文档类案匹配中，RoFormer 优于对比的 BERT 与 WoBERT；把最大截断长度提高到 1024 后，论文报告相对 WoBERT 约 1.5 个百分点的绝对提升。这说明位置编码对长输入的表示能力会实打实地影响下游表现，而不仅是短句上的损失变化。Performer 集成实验则显示，RoPE 可以被接入线性注意力框架并用于 Enwik8 语言建模，扩宽了它的适用面，而不再局限于标准二次复杂度注意力。

论文的理论结果为这些实验提供了机制解释。它把查询—键内积看作不同频率旋转项的叠加，说明各频率对应不同的距离尺度；不同频率的余弦项在聚合后，相对位移较远时会出现更强的相消，因而相关性上界随距离增长而下降。该性质与语言中“远距离关联通常更弱、但仍可能存在重要依赖”并不完全等同：衰减上界是函数形式上的性质，实际模型可以通过内容匹配和部分低频通道学习长距离依赖。因此，理论分析与实验结果是互补的，而不是“上界越小就越强”。

在消融和比较上，论文还把位置编码放在机器翻译、预训练、GLUE、线性注意力和中文长文本多个设置中检验，强调的是跨任务一致性。与只报告单一 benchmark 的工作相比，这组证据更能说明 RoPE 的通用性；但它仍不是 2023 年后大语言模型规模的实验，不能把后来在 LLaMA、Qwen 等模型上的效果倒推成这篇论文已经证明的结论。

### 6. 局限与影响

论文的局限首先在于规模与任务范围。实验主要基于 BERT-base 级别的预训练模型和 2021 年前后的任务，模型参数量、训练 token 数和上下文长度都远小于后来的大语言模型；任务以翻译、分类、句子对理解和长文本匹配为主，没有覆盖指令跟随、代码生成、多模态长上下文或数十万 token 的检索。因此，论文能证明 RoPE 是一个有效、可扩展的位置编码，但不能单独回答在现代大规模 decoder-only 模型中应如何选择频率、base、缩放和长度外推策略。

其次，RoPE 的“相对位置”与“长期衰减”性质并不自动解决长度外推。给定训练时的频率和位置范围，把序列拉长到训练外时，旋转角会进入模型没有见过的区间，注意力模式可能退化。论文后续被广泛研究的 Position Interpolation、NTK-aware scaling、YaRN 等方法，都是在 RoPE 基础上调整位置映射或频率尺度，而不是推翻了旋转机制。这些后续工作也说明了原始 RoPE 的长上下文能力需要额外的工程与训练设计。

第三，提升对线性注意力的兼容性是重要贡献，但论文只给出了原理与有限实验。线性注意力用核函数分解近似 softmax，确实能在复杂度上获益，却在容量、数值稳定性和实际硬件效率上需要额外权衡；RoPE 在其中的作用是让位置信息随查询和键的旋转进入核化计算，并不是把线性注意力本身变成更强的模型。Performer 的 Enwik8 实验规模也有限，不能据此断言所有线性注意力架构都能直接获得同等收益。

第四，旋转只作用于查询和键，这一设计在机制上是合理的：值负责参与聚合，若旋转值就会改变被加权的内容，而注意力匹配关系才是位置最应影响的部分。但它也意味着值路径不直接编码位置，某些依赖“位置到内容”的映射需要由其他层间接承担。不同实现中还要处理特征维必须是偶数、分组配对方式、位置起始编号以及 cos/sin cache 长度等细节，这些细节不一致时会造成复现偏差。

第五，论文的长期衰减分析提供的是上界，而非必然的注意力形状。模型可以学习让某些低频维度在很长距离上保持相关性，也可以利用内容相似度抵消位置惩罚；因此不能把“RoPE 会自然遗忘远处 token”当成严格行为保证。实际长上下文性能取决于训练长度、位置缩放、数据分布和任务是否需要远程检索。

尽管有这些局限，RoPE 的影响非常大。它被 LLaMA、Qwen、GPT-NeoX 等大量模型采用为默认位置编码，并成为现代 Transformer 的常见组件。因为它作用于每层的查询和键、无额外位置参数、形式简洁且保范数，工程上容易与 FlashAttention、GQA、paged attention 等优化组合。后续的上下文扩展方法和多模态位置编码，也大多以 RoPE 为基础：位置插值缩放位置索引，NTK 和 YaRN 调整频率，Qwen2-VL 的 M-RoPE 把一维旋转扩展到时间、高、宽三个轴，Qwen2.5-Omni 的 TMRoPE 再把时间轴与视频帧位置对齐。它们都是在“旋转表示相对位置”这一核心思想上做扩展，而不是另起炉灶。

### 7. 阅读路线与思考题

阅读时先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`，扩展论文与官方资源见课程 README。建议正文先读第 2 节对绝对和相对位置编码的梳理，再读第 3.1 节的形式化要求、第 3.2 节二维到高维的推导、第 3.3 节的性质和第 3.4 节的高效实现。阅读时准备好纸笔，自己从旋转矩阵推导 $R(m)^{\top}R(n)$，不要只背“RoPE 编码相对位置”这句话；然后读第 4 节的实验，注意每个任务族分别想验证 RoPE 的哪一类性质，不要把它们混成一个统一的精度结论。

可以带着以下问题读。第一，为什么要求查询与键的内积只依赖 $m-n$，这个条件对查询和键的变换有什么约束？第二，二维情况下为什么乘以 $e^{im\theta}$ 可以满足相对性，一般高维时为什么要把特征维分成多个二维块？第三，旋转矩阵为什么能保证内积只依赖相对位置，同时保持向量范数不变？第四，查询和键都旋转，值为什么不旋转？如果把旋转也施加到值上，会改变什么？第五，不同维度使用不同频率 $\theta_i$ 有什么作用，10000 的 base 和频率尺度对长上下文意味着什么？第六，论文如何解释 RoPE 随相对距离增大的长期衰减，它为什么不是对注意力行为的绝对约束？第七，为什么 RoPE 比加性绝对位置编码更容易与线性注意力兼容，Performer 实验到底验证了这一点还是只验证了可行性？第八，原始 RoPE 在超出训练长度时会遇到什么问题，位置插值、NTK 缩放和 YaRN 各改变了位置映射还是频率？第九，M-RoPE 和 TMRoPE 如何把一维旋转扩展到图像与视频的多轴位置？第十，从实验结果看，RoFormer 相比 BERT/WoBERT 的优势主要在哪些任务上，哪些结论不能外推到通用大模型？如果能写出 RoPE 的块对角旋转、证明相对内积并解释它只作用于查询和键的原因，就算真正理解了这篇论文。

## 扩展论文

- [ALiBi: Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (2108.12409)](https://arxiv.org/abs/2108.12409)
- [Self-Attention with Relative Position Representations (1803.02155)](https://arxiv.org/abs/1803.02155)
- [The Impact of Positional Encoding on Length Generalization in Transformers (2305.19466)](https://arxiv.org/abs/2305.19466)
- [Extending Context Window of Large Language Models via Positional Interpolation (2306.15595)](https://arxiv.org/abs/2306.15595)
- [YaRN: Efficient Context Window Extension of Large Language Models (2309.00071)](https://arxiv.org/abs/2309.00071)

## 官方资源

- [RoFormer 项目](https://github.com/ZhuiyiTechnology/roformer)
- [Hugging Face Transformers：Llama 模型文档](https://huggingface.co/docs/transformers/model_doc/llama)

## 学习仓库与补充资料

- [rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch)
- [Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [The Annotated Transformer](https://github.com/harvardnlp/annotated-transformer)

## 读完要能回答

1. 正弦位置编码为什么能让相对位移表示为线性变换？
2. 可学习绝对位置编码的长度外推问题是什么？
3. RoPE 为什么只旋转 Q/K，不旋转 V？旋转如何改变 attention 内积？
4. ALiBi 和 RoPE 在长度外推上的假设与做法有什么不同？
5. NoPE 为什么在部分 decoder-only 模型里仍然有效？
6. RoPE 的 base、频率、NTK 缩放、YaRN 和位置插值分别在改什么？
7. M-RoPE 的 (t,h,w) 三轴如何从一维 RoPE 扩展而来？

## 机制实验（本地可跑）

实现并比较 sinusoidal、learned、relative bias、RoPE、ALiBi、NoPE 六种位置编码；在一个小型 decoder-only 模型上训练长度 64、测试长度 128/256，记录 loss 和 attention 模式；手写 RoPE 的 rotate_half 与频率缩放并做单元测试。

## 真实任务（作品集）

在真实 Llama/Qwen 模型里定位 RoPE 的 cos/sin cache 和 Q/K 旋转位置；用 4k→8k 的扩展示例比较 positional interpolation 与 YaRN 的效果和显存。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：03 · LLM 组件：Tokenizer、归一化、激活与解码](../03-llm-foundations/README.md) · [下一站：05 · 优化器、学习率与训练工程 →](../05-llm-training-optimizers/README.md)
