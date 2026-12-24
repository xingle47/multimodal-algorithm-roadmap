# 04 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE 知识点与原理讲解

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
