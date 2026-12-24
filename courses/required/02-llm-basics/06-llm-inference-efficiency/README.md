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
- [论文原文与阅读提示](paper/README.md)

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

## 原始论文

- **标题**：Fast Transformer Decoding: One Write-Head is All You Need
- **作者**：Noam Shazeer
- **发表**：arXiv 论文（2019）
- **arXiv**：[abs/1911.02150](https://arxiv.org/abs/1911.02150)
- **PDF**：[arxiv.org/pdf/1911.02150](https://arxiv.org/pdf/1911.02150)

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

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：05 · 优化器、学习率与训练工程](../05-llm-training-optimizers/README.md) · [下一站：07 · ViT →](../../03-vision-multimodal/07-vit/README.md)
