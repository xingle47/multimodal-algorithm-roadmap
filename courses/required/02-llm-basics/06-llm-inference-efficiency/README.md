# 06 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE

> L · LLM 基础　｜　必修　｜　主论文：**Fast Transformer Decoding: One Write-Head is All You Need**

> **提示**：本机的 FlashAttention 编译依赖 CUDA 版本；若编译失败，先跑通 KV cache 和 GQA，不要卡在安装上。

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

VLM 的视觉 token 会把上下文拉长，推理成本往往才是算法落地的瓶颈。你要能计算 KV cache、理解 MQA/GQA、知道 FlashAttention 和量化改变了什么、以及 MoE 为什么能省算力。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

VLM 的视觉 token 会把上下文拉长，推理成本往往才是算法落地的瓶颈。你需要能计算 KV cache、理解 MQA/GQA、知道 FlashAttention 和量化改变了什么、以及 MoE 为什么能省算力。本课用一个小 decoder-only Transformer 实现增量 KV cache，把 MHA 切换成 MQA/GQA，基准测试 batch=1/4 时每 token 延迟和显存随序列的变化；再实现 INT8 逐通道伪量化，观察 logits 误差和理论权重字节数。学完应能回答 README 的七个问题，并区分“算法省了什么”与“kernel 实现省了什么”。

## 2. 前置知识

需要 03 课的注意力、RMSNorm、语言模型组件，02 课的 $Q/K/V$ 形状与因果 mask。理解矩阵乘法、softmax、内存带宽、FP16/BF16/INT8 的基本概念。最好知道 prefill（整段输入并行处理）与 decode（逐 token 生成）的区别，以及“计算受限”和“访存受限”的直觉。

## 3. 核心概念与公式

**KV cache。** 自回归解码时，新的 query 只需要和历史上所有 key 做相似度，再把历史 value 加权求和。因此可以缓存每层每步的 $K$、$V$，避免对历史 token 重复计算。若层数 $L$、KV 头数 $H_{\text{kv}}$、每头维度 $d$、batch 为 $B$、当前序列长度 $S$、每个元素 $b$ 字节，则

$$
\text{KV bytes}=2\times L\times H_{\text{kv}}\times d\times B\times S\times b
$$

前面的 2 表示 $K$ 和 $V$ 两份。序列增加时它线性增长，batch 也线性增长；这是 VLM 长上下文显存的主要来源之一。decode 每步只算一个 token 的 $Q$，却要读取整个 cache，算术强度低，通常受内存带宽限制；prefill 阶段并行处理整段输入，矩阵乘更大，更多时候受计算限制。

**MHA / MQA / GQA。** MHA 中每个 query 头都有独立的 $K/V$ 头，$H_{\text{kv}}=H$。MQA 让所有 query 头共享一个 $K/V$ 头（$H_{\text{kv}}=1$），大幅减少 KV cache 和 $K/V$ 投影参数；GQA 介于两者之间，每 $g$ 个 query 头共享一个 KV 头，$H_{\text{kv}}=H/g$。实现上，GQA 在注意力前用 `repeat_kv` 把 KV 头按组复制到 query 头数；共享 KV 会损失一部分表达能力，但能降低显存和带宽，是现代大模型常见的折中。注意 MQA/GQA 减少的是 $K/V$ 头与 cache，不会减少 query 头数。

**FlashAttention。** 它不是近似注意力，也不改变注意力的数学定义，而是精确计算。标准实现会把 $T\times T$ 的 scores 矩阵写到高带宽显存再读回；FlashAttention 分块把 $Q/K/V$ 加载到片上高速缓存，用在线 softmax 逐步累积，避免物化完整的 $T\times T$ 矩阵，从而减少显存读写。它主要优化 IO 和显存占用，标准注意力 $\mathcal{O}(T^2d)$ 的浮点运算量并不因此消失；对很短序列它未必更快，因为分块也有开销。FlashAttention-2 进一步改进并行度和任务划分。

**PagedAttention。** 把 KV cache 切成固定大小的块，像操作系统的虚拟内存页一样按需分配和管理，减少为每个请求预留连续大块空间造成的碎片，并支持不同序列共享前缀块。它优化的是服务系统的显存管理，不改变注意力公式。

**量化。** 权重量化把 FP 权重映射到低位整数表示：先定 scale，例如逐输出通道 $s=\max|w|/127$，然后 $q=\mathrm{round}(w/s)$ 并截到 $[-127,127]$，推理时用 $q\cdot s$ 近似。GPTQ/AWQ 是常见的训练后量化方法，分别从误差补偿和激活感知角度选择量化参数；INT8 是 1 字节、4bit 权重只需半字节。误差来自舍入、低比特分辨率以及权重/激活中的离群值；量化 weight 还是 activation、逐张量还是逐通道、是否校准，都会影响精度。权重量化能减少显存和带宽，但实际加速还取决于是否有匹配的 kernel；本实验的“伪量化”仍用 float 计算，不能测到真实 INT8 加速。

**推测解码。** 用一个便宜的小模型先提出若干候选 token，再由目标模型一次前向并行验证；正确接受时，多个 token 只需一次目标模型计算。只要按目标分布与草稿分布的比例进行接受/拒绝采样，最终输出分布可以保持（在合适的精确验证下），所以它主要改变吞吐而不是模型本身；草稿质量差、接受率低时可能不划算。

**MoE。** 混合专家里每个 token 经过 router 选出 top-k 个专家，输出是专家结果的加权和：$y=\sum_i g_i(x)E_i(x)$。训练时通常加负载均衡损失，避免所有 token 都挤到少数专家；还会用容量因子和 token drop 控制计算。MoE 的“激活参数量”只算被选中的专家，总参数量仍然很大，所以显存要能放下所有专家参数；算力节省来自稀疏激活，而不是参数被删除。

## 4. 模型结构 / 算法流程与数据流

`GPTConfig` 保存词表、层数、$d_{\text{model}}$、query 头数和 KV 头数；`RMSNorm` 做无中心化归一化；`repeat_kv` 用 `repeat_interleave` 把 $(B,H_{\text{kv}},T,D)$ 扩展到 $(B,H_q,T,D)$；`scaled_dot_product_attention` 手写 $QK^\top/\sqrt{D}$、因果 mask 和 softmax；`Attention` 的 q_proj 输出 $H_q\times D$，k_proj/v_proj 输出 $H_{\text{kv}}\times D$，`o_proj` 回到 $d_{\text{model}}$。带 cache 时，当前 $K/V$ 与 cache 沿序列维拼接，返回新的 $(k,v)$；`Block` 先 RMSNorm 再注意力，再 RMSNorm 再 MLP。`TinyGPT.forward(tokens, caches, start_pos)` 按 start_pos 取位置嵌入，逐层传递 cache，输出 logits 和每层新 cache。`incremental_logits` 逐步送入单个 token，验证增量解码与整段前向的一致性。`kv_cache_bytes` 给出公式，`measured_cache_bytes` 累加实际张量字节数。`quantize_weight_per_channel` 做逐通道对称 INT8 伪量化，`fake_quantize_model` 深拷贝模型并替换线性层权重，不修改原模型。

## 5. 训练目标与推理流程

本课机制实验不训练模型，权重随机初始化，重点验证 cache 和量化的数据流。实验中 MHA、MQA、GQA 的参数量分别是 148,160、135,872、139,968，query 形状 $(1,4,16,16)$，KV 形状分别为 $(1,4,16,16)$、$(1,1,16,16)$、$(1,2,16,16)$；增量解码与整段前向的 logits 最大误差在 $4.77\times10^{-7}$ 以内，说明缓存拼接和位置处理正确。理论 KV cache：batch=1、FP16 时，toy 模型在 $\text{seq}=256\to4096$ 从 128.0KB 增至 2048.0KB，示例 32 层模型从 32.0MB 增至 512.0MB；实测 MHA $\text{seq}=512$ 为 524,288 字节，与公式完全相等。decode 基准的 prefill 和 per-token 毫秒数显示，MQA/GQA 的 prefill 更快，但 per-token 延迟不一定同比例下降——这受 kernel、缓存读取和实现方式影响，不能只看参数量。INT8 伪量化后 logits MSE 约 $5.38\times10^{-6}$、最大绝对差约 $9.81\times10^{-3}$，权重从 FP32 的 294,912 字节降到含 scale 的 77,824 字节。推理流程分为 prefill 和 decode：prefill 处理提示并填满 cache，decode 每步只差一个 token 的查询，必要时按采样策略选下一个 token。

## 6. 关键设计取舍与常见误区

第一，KV cache 随序列长度和 batch 线性增长，不是随层数平方增长；计算它时要乘 2（$K$ 和 $V$）和 dtype 字节数。第二，GQA/MQA 是以少量质量换取 KV 显存和带宽；不要把 query 头数也减掉，也不要误以为参数总量成比例下降。第三，FlashAttention 不是“近似”或“减少 FLOPs”的黑魔法；它精确等价，主要解决显存读写和占用，短序列上可能不如普通实现。第四，PagedAttention 解决的是显存碎片与共享，不是注意力算法；服务系统需要它，单请求小实验不一定体现。第五，量化要区分 weight-only 与 W8A8、逐张量与逐通道、对称与非对称；伪量化用 float 计算，不能据此报告真实 INT8 速度。第六，推测解码的分布保持依赖正确的接受准则；草稿模型与目标模型差异大时吞吐提升有限。第七，MoE 省的是激活计算，不是显存；负载均衡损失、专家容量、路由稳定性都是训练重点。第八，本实验的延迟是 toy 规模，受 kernel 和测量开销影响，不能等同于生产系统性能。

## 7. 与本课机制实验的对应

`impl/core.py` 覆盖本课所有核心符号：`GPTConfig`、`RMSNorm`、`repeat_kv`、`scaled_dot_product_attention`、`Attention`、`MLP`、`Block`、`TinyGPT`、`incremental_logits`、`kv_cache_bytes`、`measured_cache_bytes`、`quantize_weight_per_channel`、`fake_quantize_model` 和 `count_parameters`。`run.py` 对 MHA/MQA/GQA 三种 KV 头配置做前向和增量一致性检查，打印参数量与形状；再比较理论 cache 随长度变化，并测试实测值与公式是否相等；最后做 INT8 伪量化并报告误差和字节数。结果中的 524288B 实测等于公式、三种 attention 的 max_diff 在 $5\times10^{-7}$ 以内、toy cache 与 32 层示例都随序列线性增长，说明机制正确。README 的真实任务是用 vLLM 或 Transformers 部署 Qwen2.5-VL-3B/InternVL2.5-1B，测试 batch=1/4/8 和不同 max_new_tokens 的 p95 延迟、吞吐、显存，并对比 BF16 与官方量化版本；那一步才会暴露真实 kernel 和显存管理的差异。

## 8. 自测与论文阅读提示

先回答 README 的七个问题，并亲手代入数字算一遍 KV cache：取 $L$、$H_{\text{kv}}$、$d$、$B$、$S$ 和 dtype，验证单位换算。读主论文《Fast Transformer Decoding: One Write-Head is All You Need》（arXiv:1911.02150）理解 MQA，再读 GQA（arXiv:2305.13245）、FlashAttention（arXiv:2205.14135）和 FlashAttention-2（arXiv:2307.08691）、PagedAttention（arXiv:2309.06180）、GPTQ（arXiv:2210.17323）、AWQ（arXiv:2306.00978）、推测解码（arXiv:2211.17192）以及 Switch/Mixtral 的 MoE 资料。读的时候始终问：这个方法是改公式、改 IO、改显存管理，还是改服务调度？回到实验里，把 `n_kv_heads` 从 4 改成 2/1，记录参数量和 cache 变化；再比较随机权重与训练后量化模型的误差，避免把 toy 数值当成论文结论。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Fast Transformer Decoding: One Write-Head is All You Need
- 作者：Noam Shazeer
- 发表：arXiv 论文（2019）
- arXiv：<https://arxiv.org/abs/1911.02150>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only llm-inference-efficiency --papers`）

### 1. 研究背景与问题

Transformer 训练时可以把整段序列并行送入注意力层，但自回归生成不同。生成第 $t+1$ 个 token 之前，必须先生成第 $t$ 个 token，再把它作为下一步输入，因此序列位置之间存在数据依赖，无法像训练那样一次性并行计算所有查询。为了不重复计算历史 token，推理系统通常缓存每一层已经产生的键和值，当前步只用新的查询与整段缓存交互。这就是 KV cache 的基本动机。问题在于：KV cache 需要反复从显存读取，而每一步的计算量相对很小。

在 GPU 或 TPU 上，计算吞吐往往远高于显存带宽。论文用操作数和访存量之比说明，标准批量注意力的访存/计算比大致为 $O(1/k+1/(bn))$，其中 $b$ 是 batch、$n$ 是序列长度、$k$ 是每个头的键维度；这个比值较低时，矩阵乘法可以充分利用算力。到了增量解码，每步只产生新的查询，却要读取随历史长度增长的 $K$、$V$，访存/计算比中的 $n/d$ 项会变得不可忽略；当序列较长或 batch 较小，解码就从计算受限转成显存带宽受限。仅仅缩短序列或减少参与注意力的位置，会改变模型能看多远；论文要寻找的是不牺牲注意力范围的另一条路线。

作者注意到，多头注意力中多个头分别计算查询、键、值并各自保存一份 $K$、$V$，但真正需要多个“提问方式”的是查询；键和值是供所有头查询和聚合的信息。于是核心问题是：如果保留多个查询头，只共享一组键和值，即把 $K$、$V$ 的“头”维度去掉，是否能显著减小增量解码需要反复加载的张量，从而加速生成，同时把质量损失控制在很小范围？论文用 multi-query attention（MQA，多查询注意力）回答这个问题，并用 WMT 2014 英德翻译和 One Billion Word 语言建模做实验验证。

### 2. 核心贡献

第一，论文提出多查询注意力。它保留标准多头注意力的多个查询头和输出头，但所有查询头共享同一组键和值；与多头注意力相比，它去掉的是 $K$、$V$ 以及对应投影矩阵中的“头”维度，而不是去掉查询的多样性。给定 $h$ 个查询头、每个头维度 $k$，MQA 只需要一个维度为 $k$ 的键/值头，而不是 $h$ 个。

第二，论文对训练和增量解码的访存与计算关系做了系统分析。批量训练时，操作数与访存量之比主要受 $k$ 和 $bn$ 影响；增量解码时，历史 $K$、$V$ 的读取带来了随 $n$ 增长的项。MQA 把每步需要重新加载的键值张量缩小 $h$ 倍，从而在理论上把该部分访存负担降低 $h$ 倍；这直接解释了为什么它改善的是生成延迟，而不是训练吞吐。

第三，论文说明了 MQA 的实现非常简单。在批量矩阵形式下，只需把 $K$、$V$ 投影从带 $h$ 维的张量改成单个头，并在注意力权重与值相乘时让查询头共享这一个结果；增量解码的代码同样只是删除 `einsum` 中表示 $K$、$V$ 头维的符号。它与已有的一阶优化并不冲突，而且不改变注意力分数的缩放、softmax 和掩码方式。

第四，论文在 WMT 2014 英语—德语翻译和 One Billion Word Benchmark 上实验，比较多头注意力、MQA、减少头数、减小头维度等方案，并额外训练 local attention 版本检验正交性。在保持总参数量大致相同的条件下，MQA 的翻译 BLEU 和语言模型困惑度只比多头基线略差，但优于简单减少头数或头维度的方案；其解码速度却显著更快。

第五，论文指出 MQA 是更广泛推理效率路线中的一个正交维度：它主要节省 KV cache 的显存和内存带宽，可与局部注意力、批量推理和并行实现叠加。论文虽发表于 2019 年，却直接启发了后来 GQA 等方法，并成为大语言模型推理优化的基础组件之一。

### 3. 方法与结构

先回顾标准多头注意力。对 $b$ 条序列、$m$ 个历史位置、模型维度 $d$、$h$ 个头、每头键维度 $k$，输入 $X\in\mathbb{R}^{b\times n\times d}$、记忆输入 $M\in\mathbb{R}^{b\times m\times d}$，多头注意力会为每个头分别计算查询、键、值：

$$
Q_h=X P_q^{(h)},\qquad K_h=M P_k^{(h)},\qquad V_h=M P_v^{(h)}.
$$

堆叠所有头后有 $Q\in\mathbb{R}^{b\times h\times n\times k}$、$K\in\mathbb{R}^{b\times h\times m\times k}$、$V\in\mathbb{R}^{b\times h\times m\times k}$。对每个头，

$$
\mathrm{logits}_{h}=\frac{Q_h K_h^{\top}}{\sqrt{k}},\qquad
\mathrm{weights}_{h}=\mathrm{softmax}(\mathrm{logits}_{h}+\mathrm{mask}),
$$

再把 $\mathrm{weights}_h V_h$ 拼接，通过输出投影 $P_o$ 得到 $b\times n\times d$ 的输出。每个头都保存自己的 $K$、$V$，这是多头注意力的关键容量来源，也是增量解码时需要读取的显存来源。

MQA 的改动非常集中：查询仍然有 $h$ 个头，$Q\in\mathbb{R}^{b\times h\times n\times k}$；键和值则只有一个头，

$$
K=M P_k\in\mathbb{R}^{b\times m\times k},\qquad
V=M P_v\in\mathbb{R}^{b\times m\times k},
$$

其中 $P_k,P_v\in\mathbb{R}^{d\times k}$，不再有 $h$ 个投影。对每个查询头 $i$，计算 $Q_iK^{\top}$，得到一个 $n\times m$ 的分数矩阵；$h$ 个查询头共享同一个 $K$，得到的 logits 堆叠后仍是 $b\times h\times n\times m$，随后 softmax 并乘以共享的 $V$，输出 $b\times h\times n\times v$；最后按标准方式拼接头、经过 $P_o$ 投影回模型维度。对于 $k=v$ 的常见设置，可以把 $K$、$V$ 看成每层只有一份缓存，而查询有 $h$ 种。

KV cache 的规模可以直观写出。设每层有 $H_{\mathrm{kv}}$ 个键/值头，每头维度为 $d_k$，层数为 $L$，batch 为 $b$，历史长度为 $s$，每个元素占 $e$ 字节，则缓存大小为

$$
\text{KV bytes}=2\times L\times H_{\mathrm{kv}}\times d_k\times b\times s\times e.
$$

前面的 2 对应键和值两份。标准 MHA 中 $H_{\mathrm{kv}}=h$，而 MQA 中 $H_{\mathrm{kv}}=1$；因此缓存总量和每步需要重新读取的键值数据都缩小约 $h$ 倍。这个结论只针对 KV cache，不包括模型权重、激活或其他状态。注意 $h d_k$ 通常等于模型维度中分配给注意力的那一部分；共享后的 $K$、$V$ 并不是把完整模型宽度复制一次，而是每个头维度上共享一份。

增量解码的数据流如下。给定前缀，编码器或前置层处理已有 token，得到每层的 $K$、$V$ 并写入缓存。生成下一 token 时，当前步的隐藏状态只产生 $Q$ 以及新的 $K$、$V$；把新 $K$、$V$ 追加到缓存，然后计算当前查询与全部缓存的注意力，最后得到输出并生成 token。MQA 的缓存形状从 $b\times h\times s\times k$ 变为 $b\times s\times k$，每步从缓存读取的数据量相应下降。值仍然需要按注意力权重加权，因此 $V$ 也缓存；只是 $K$、$V$ 不再按 $h$ 个头分别存储。

论文的复杂度分析揭示了为什么这种改动对增量推理格外重要。对增量 MHA，随着生成 $n$ 个 token，每一步都要访问历史 $K$、$V$，总访存量中出现随 $n^2$ 增长的项；用论文的分析语言，增量阶段的访存/计算比含有一个 $n/d$ 项。MQA 通过让所有查询头共享同一个键/值头，把这一项缩小 $h$ 倍；对于较大的 $h$，这就是数量级的改善。训练阶段情况不同：因为整个序列已经给定，所有查询可以并行计算，矩阵乘法的算术强度高，减少 $K$、$V$ 的独立头数对训练总计算量几乎没有帮助，因而论文实验中训练速度基本不变，提升集中在逐步生成。

这种设计与“减少头数”或“减小每头维度”有本质区别。减少头数会同时减少查询的多个子空间表达能力；减小 $d_k$ 会降低每个查询向量和键向量能表示的匹配特征维度；这些变化属于模型容量层面的取舍。MQA 保留全部查询头，失去的只是各头独立的键/值投影，因此每个头仍可以提出不同的问题，只是从同一份键值存储中读取答案。它的效果和代价都需要通过实验衡量：共享键值可能限制一部分表示灵活性，但不会减少查询注意力的种类。

### 4. 数据、训练与实验设置

机器翻译实验遵循 Vaswani 等人在 WMT 2014 英语—德语翻译上的设置。基线是一个 6 层 encoder—decoder Transformer，$d_{\mathrm{model}}=1024$、前馈网络隐藏维度 $d_{\mathrm{ff}}=4096$、$h=8$ 个头、每个头 $d_k=d_v=128$，使用可学习位置嵌入，并在 token 嵌入层与输出层之间共享权重。基线及全部变体的参数量约 2.11 亿。所有模型训练 10 万步，约 20 个 epoch；每个 batch 包含 128 个样本，输入和目标各取 256 个 token，长句被拼接或切分到该长度。训练使用 32 核 TPUv3 集群，每个模型约 2 小时。MQA 版本替换编码器自注意力、解码器自注意力和编—解码交叉注意力中的全部注意力层；由于共享键值后投影参数减少，作者把前馈隐藏维度从 4096 扩到 5440，使总参数量与基线保持相同，避免把参数差异误当成结构差异。

另一组语言建模实验使用 One Billion Word Benchmark。基线是 6 层 Transformer 解码器，$d_{\mathrm{model}}=1024$、$d_{\mathrm{ff}}=8192$、$h=8$、$d_k=d_v=128$，总参数量约 1.92 亿；各变体也调整到相同参数量。训练 13.6 万步、约 10 个 epoch，batch 含 6.4 万个 token，同样使用 32 核 TPUv3，约 3 小时。翻译任务按编码器—解码器设置训练；语言模型按自回归目标训练，评估词级困惑度。这两类任务都使用标准交叉熵训练，没有引入新的训练目标或辅助损失。

评测分为质量和速度两个方面。机器翻译在开发集上用贪心最大似然解码，计算 BLEU 以及以子词为单位的困惑度；测试集同时报告贪心解码和束宽为 4、长度惩罚 $\alpha=0.6$ 的 beam search BLEU，并使用 SacreBLEU 的 WMT14 英语—德语分词设置。语言模型在开发集上报告按词计算的困惑度。速度在单块 TPUv2（8 核）上测量，训练步包含 3.2768 万输入 token 与 3.2768 万目标 token；增量推理测 batch 为 1024 条序列的贪心生成，源长度和目标长度均为 128。表 2 同时报告贪心与 beam-4 的单 token 摊销耗时，这使“平均每个输出 token 花多少微秒”可以直接比较，而不是只比较某种输入下的墙钟时间。

对照设计有几个特点。第一，MQA 与同参数量的标准 MHA 比较，隔离键值共享这一变量；第二，加入减少头数或缩小 $d_k,d_v$ 的方法，用来回答“直接把模型变小”能否达到同样速度和效果；第三，加入 local attention 版本，解码器自注意力只看当前和之前 31 个位置，检验局部注意力与 MQA 是否正交；第四，翻译与语言建模、质量与速度分别测量。阅读实验数字时要牢记，训练约 2 小时或 3 小时是小规模设置，解码时间也依赖硬件、序列长度、batch 和实现；这些结果支持机制判断，不等于现代推理系统的绝对值。

### 5. 主要结果与证据

质量方面，WMT 2014 英语—德语的开发集结果显示，多头基线的贪心 BLEU 为 26.7、对数子词困惑度 $\ln(\mathrm{PPL})$ 为 1.424；MQA 的对应结果为 26.5 和 1.439，略差但并不悬殊。测试集上，MQA 在贪心解码时为 27.5，束宽 4 时为 28.5；多头基线分别为 27.7 和 28.4。也就是说，不同解码方式下差异都很小，MQA 在 beam-4 测试上甚至略高，不能把它概括为在所有指标上严格变差。论文还比较了把键值总宽度缩为原来的约 $1/8$ 的多头配置，例如查询头数与每头键值维度分别为 $1$ 和 $128$、$2$ 和 $64$、$4$ 和 $32$、$8$ 和 $16$；这些方案同时减少了查询头数、头维度或两者，质量下降更明显。MQA 在保持全部查询头的同时共享键值，质量更接近基线。

语言建模的结果方向一致。One Billion Word 开发集上，多头模型困惑度为 29.9，MQA 为 30.2；减少头数或维度的替代方案约为 30.9 到 31.2。MQA 稍逊于同参数量多头模型，却稳定好于简单削减注意力容量的方案。这个对照很重要：它表明“共享键值”与“直接减少头数或头维度”不是等价操作，前者在给定参数量约束下保留了更多查询侧表达能力，因此质量代价更小。

速度方面的改善集中在增量解码。训练时，多头模型每步 433 毫秒，MQA 为 425 毫秒；论文换算成摊销训练成本约为 13.2 与 13.0 微秒，差别很小。编码一次 1024 条、源长 128 的批次时，多头耗时约 222 毫秒，MQA 为 195 毫秒，摊销到每个源 token 为 1.7 与 1.5 微秒，提升有限但方向一致。真正显著的是解码器逐步生成：多头基线每步约 47 毫秒，MQA 约 3.9 毫秒，摊销到每个输出 token 分别为 46 和 3.8 微秒；在 beam-4 下分别是 203 和 32 微秒。这个量级差异与“解码受 KV 读取带宽限制”的解释一致：编码器一次可以并行处理整段查询，而解码器每一步都要重新读取随长度增长的缓存，MQA 缩小了读取对象。

局部注意力的结果支持正交性。把解码器自注意力限制在最近 32 个位置后，多头局部模型解码耗时 23 微秒，MQA 局部模型为 3.3 微秒；两者组合仍保留大幅加速，同时质量在可比范围。这说明减少访问位置数与减少每个位置的键值头数解决的是不同维度的开销：前者限制注意力窗口，后者缩小窗口内共享的记忆。论文并非声称 MQA 能替代所有效率方法，而是给出一种可与局部注意力等方法叠加的结构选择。

论文的理论分析与实验结果相互支撑。增量 MHA 的访存量中有与历史长度和头数相关的项，MQA 在 $K$、$V$ 上去掉头维后，该项按 $h$ 倍下降；实验正好观察到编码器改善小、解码器改善大，以及 batch 较大时每步读取缓存的收益明显。需要指出，表中的微秒数是小规模 TPU 实验的摊销测量，包含填充、实现对形状的约束等因素；论文也提到为固定形状使用了 padding 和 masking。它证明的是“相同质量下，MQA 的增量解码可以快得多”，而不是“任何硬件、任何序列长度都精确快 12 倍”。

### 6. 局限与影响

第一，MQA 的质量代价虽然小，但不是零。WMT 和语言模型结果都显示其困惑度略高于标准多头；在需要高度多样化的注意力模式、复杂推理或更大规模训练时，每个头共享同一套键/值投影可能限制表达。论文没有在大语言模型、长上下文检索或生成多样性的设置下检验这种损失如何随模型规模放大。后来的 GQA 把“所有头共享”推广为“每组查询头共享一个键值头”，就是在质量与缓存之间寻找更细的折中。

第二，MQA 减少的是 KV cache 的存储和带宽，不减少注意力的全部计算量。查询与每个历史位置仍要计算相似度，softmax 仍然作用于整个可见上下文；在足够长的序列或足够大的 batch 下，算术量本身仍可能成为瓶颈，或者模型权重读取、激活和其他层成为主要限制。因此 MQA 不是“让长上下文免费”：它需要与 FlashAttention、分块注意力、PagedAttention、KV 量化、序列并行等技术组合。它也不改变注意力的数学定义，不是对分数的近似。

第三，方式与设置有限。实验覆盖 2014 年英德翻译和 One Billion Word 语言建模，模型约 2 亿参数，解码 batch 为 1024，硬件为 TPU。对训练速度几乎没有影响，意味着 MQA 的收益高度依赖“增量推理、batch 足够大、生成占主导”的场景；若主要成本在 prefill、训练或 batch 为 1 的交互式解码，收益比例、内存访问模式和硬件效率都会不同。论文没有给出端到端服务吞吐、不同精度或长上下文的系统结果。

第四，训练与推理并非完全无代价。共享键值改变了梯度的结构，可能影响优化稳定性；论文报告训练损失与质量基本正常，但这不等于在所有学习率、模型宽度和并行策略下都无需调整。FFN 扩宽到 5440 保持参数量相等，也说明不能把计算量、参数量、缓存大小当成同一件事：MQA 的参数量下降可以转移到前馈层，而缓存仍按头数显著缩小。论文的速度测量没有涵盖所有 kernel 实现和编译器优化，实际收益会随推理框架、缓存布局和批量大小变化。

尽管如此，MQA 的影响很深远。它给出了一个几乎零成本、结构清晰的 KV cache 压缩办法，成为大语言模型高效推理的基石之一。PaLM、Falcon、ChatGLM 等模型采用了 MQA 或类似共享键值的设计；后来 GQA（Grouped-Query Attention）将查询头分组共享键值，成为 Llama 2、Mistral 等模型的常见选择，可以看作对 MQA 质量—缓存折中的推广。现代推理系统又在其上叠加 FlashAttention、PagedAttention、KV 量化与投机解码：MQA/GQA 降低需要存储和读取的缓存，FlashAttention 减少注意力矩阵的额外显存并提升 IO 效率，PagedAttention 管理不同请求的缓存碎片，量化减少每个缓存元素的字节数，这些技术彼此正交。把本论文放回这一谱系，就能理解它解决的是“缓存有多少个键值头要读”的精度，而不是全部推理优化。

### 7. 阅读路线与思考题

阅读时先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`，扩展论文与官方资源见课程 README。建议先读第 2 节对批量注意力和增量注意力的对照，尤其是“训练时可以并行、生成时不能并行”的差别；再读第 2.4 节和 3.1 节的访存分析，然后读第 3 节的 MQA 定义与代码式伪代码，最后读第 4 节的实验表格。读公式时不要只记 MQA 是“共享 K/V”，而要分别回答：哪些张量减少了、哪些没有减少、在哪一个阶段获得收益、质量在哪里发生取舍。可以对照课程实现中的 `RepeatKV`、`n_kv_heads` 和 `kv_cache_bytes`，理解 MQA 是 $H_{\mathrm{kv}}=1$ 的特例、GQA 是一般情况。

可以带着以下问题读。第一，为什么训练时注意力可以并行计算，而增量生成时每一步只能用当前新查询？第二，为什么增量解码会变成访存受限，计算量和访存量分别如何随序列长度 $s$ 增长？第三，多头注意力中 $Q$、$K$、$V$ 的头数相同，MQA 改变了哪些头数、分别对质量和 KV cache 有什么影响？第四，KV cache 公式中的 $2$、层数和头数分别代表什么，为什么共享 $K$、$V$ 能把缓存缩小 $h$ 倍？第五，MQA 训练时间几乎不变、解码时间大幅下降，这个对比说明了什么？第六，论文如何设计对照来区分 MQA、减少头数、减小头维度和局部注意力，这些变体的质量为什么不同？第七，WMT 和语言建模的质量数字应当怎样解读，能不能把 26.5 与 26.7 说成 MQA 全面更差，或者把测试集的 28.5 与 28.4 说成 MQA 必然更好？第八，为什么后来的 GQA 要在 MQA 与 MHA 之间取中间值，它增加了什么自由度？第九，MQA 与 FlashAttention、PagedAttention、KV 量化、投机解码各解决推理链条中的哪一段，能否互相替代？第十，如果只允许改一个超参数来降低长上下文推理显存，你会选 $H_{\mathrm{kv}}$、层数、序列长度还是缓存字节数，各有什么代价？如果能画出 MQA 在批量训练和增量解码两种情形下的张量形状，并解释缓存读取为何减少，就把握了这篇论文的核心。

## 扩展论文

- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2305.13245)](https://arxiv.org/abs/2305.13245)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2205.14135)](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (2307.08691)](https://arxiv.org/abs/2307.08691)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention (2309.06180)](https://arxiv.org/abs/2309.06180)
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (2210.17323)](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration (2306.00978)](https://arxiv.org/abs/2306.00978)
- [Fast Inference from Transformers via Speculative Decoding (2211.17192)](https://arxiv.org/abs/2211.17192)
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity (2101.03961)](https://arxiv.org/abs/2101.03961)
- [Mixtral of Experts (2401.04088)](https://arxiv.org/abs/2401.04088)

## 官方资源

- [FlashAttention](https://github.com/Dao-AILab/flash-attention)
- [vLLM](https://github.com/vllm-project/vllm)
- [Hugging Face KV cache 文档](https://huggingface.co/docs/transformers/en/kv_cache)

## 学习仓库与补充资料

- [Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Hugging Face: 量化文档](https://huggingface.co/docs/transformers/quantization)

## 读完要能回答

1. 为什么 decode 阶段主要受内存带宽限制？KV cache 的显存公式是什么？
2. MQA 和 GQA 各让多少个 query head 共享一个 K/V head？效果和速度怎么权衡？
3. FlashAttention 是近似算法吗？它优化了什么（IO、显存、还是 FLOPs）？
4. PagedAttention 如何减少 KV cache 碎片？
5. GPTQ、AWQ、INT8、4bit 量化分别在量化权重还是激活？误差从哪里来？
6. 推测解码为什么能保持输出分布（或近似保持）？
7. MoE 的 router、负载均衡损失和激活参数量如何理解？

## 机制实验（本地可跑）

用一个小 decoder-only Transformer 实现增量 KV cache、MHA→MQA→GQA 的切换和 attention 计算；基准测试 batch=1/4 下每 token 延迟与显存随序列长度的变化。实现一个 INT8 动态权重量化版本，报告困惑度和速度差异，并解释哪些差异来自 kernel。

## 真实任务（作品集）

用 vLLM 或 Transformers 部署 Qwen2.5-VL-3B/InternVL2.5-1B，测试 batch=1、4、8 和不同 max_new_tokens 下的 p95 延迟、吞吐、显存；对比 BF16 与官方量化版本。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：05 · 优化器、学习率与训练工程](../05-llm-training-optimizers/README.md) · [下一站：07 · ViT →](../../03-vision-multimodal/07-vit/README.md)
