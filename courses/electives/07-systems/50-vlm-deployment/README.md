# 50 · VLM 部署与推理系统

> S · 系统与部署（选修）　｜　选修　｜　主论文：**Efficient Memory Management for Large Language Model Serving with PagedAttention**

> **提示**：impl 是 CPU 机制模拟：max_abs_diff=0.00e+00 验证分页与连续注意力的等价；naive_waste_ratio=0.792、paged_internal_frag=0.034 展示分页对浪费的改善；continuous/static 吞吐比 1.46、TTFT 比 0.49 仅来自固定合成 trace，不能当作论文的 2–4 倍结果。实现未包含真实 CUDA kernel、引用计数/COW、抢占/swap、视觉编码器与量化；max_images 与 prefill_flops 是解析估算。论文报告的 20.4%–38.2% 有效 KV cache 利用率与 2–4 倍吞吐提升请以 paper/README.md 和原文为准，真实 GPU 部署请按 real_practice 完成。

## 先修

07 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE、21 · LLaVA-OneVision

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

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

VLM 服务的瓶颈常常不在单次矩阵乘，而在 KV cache 的显存管理与请求调度：高分辨率图像的视觉 token 会把序列拉长，KV cache 随 token 数线性增长，prefill 的注意力项随长度平方增长，而并发数受剩余显存限制。PagedAttention 把 KV cache 切成固定大小的块，用 block table 映射到非连续物理块，在保持注意力数学不变的前提下把浪费从“按最大长度预留”降到最后一个块的粒度，并支持跨序列共享；在此基础上，vLLM 结合 continuous batching、抢占与重算，把显存节省转化为吞吐。论文报告现有系统 KV cache 有效利用率仅 20.4%–38.2%，vLLM 在相同延迟下最高提升 2–4 倍。理解这套机制，是理解 VLM 服务中视觉 token 预算、并发与延迟、量化与吞吐权衡的前提。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

VLM（Vision-Language Model，视觉语言模型）把图像编码成视觉 token，再与文本 token 一起送入自回归语言模型生成回答。部署 VLM 时，决定服务能力的往往不是单次矩阵乘的速度，而是显存里能同时放下多少请求的 KV cache，以及调度器能否在延迟目标下把这些请求组织成足够大的 batch。一张高分辨率图片经过 patch 切分和视觉投影后可能产生数百到上千个 token；这些视觉 token 与文本 prompt 一起形成 prefill 序列，既增加 KV cache 占用，又抬高 prefill 计算量。同一台 GPU 还要容纳模型权重、视觉编码器、激活和其它请求的状态，于是并发数、延迟与吞吐之间形成紧密耦合。

本课围绕四个关键词：KV cache、PagedAttention、continuous batching 和视觉 token 预算。我们先推导 KV cache 的大小从哪里来，为什么“按最大长度预留连续显存”的朴素做法会浪费大量显存；再学习论文 *Efficient Memory Management for Large Language Model Serving with PagedAttention* 提出的分页式 KV cache 管理；随后把 continuous batching 的迭代级调度与静态批处理放在同一个离散时间模拟器里比较；最后估算不同图像分辨率与空间合并配置下的视觉 token、KV 显存、并发图片数和 prefill 计算量。量化作为降低权重与 KV 显存的手段也会在概念上讨论，并说明它带来的精度和内核支持代价。

这门课不是训练 VLM，也不是复刻 vLLM 的全部工程。实验是 CPU 上的机制级模拟，不下载权重、不访问网络；目的是把公式、张量形状、调度逻辑和评测指标连起来，为真实 GPU 上的 `real_practice` 打好基础。

## 2. 前置知识

学习本课前，最好已经掌握以下内容。第一，decoder-only Transformer 的自注意力、QKV 投影、多头注意力与 GQA（Grouped-Query Attention）；第二，prefill 与 decode 两个阶段的差别，以及 KV cache 为什么能避免重复计算历史 token 的键值；第三，ViT 的 patch 切分、视觉编码器输出和视觉—语言投影器（projector），也就是图像如何变成 LLM 能读入的 token；第四，用矩阵乘法、显存字节数和 FLOPs 做数量级估算的习惯；第五，延迟与吞吐的常见定义，例如 TTFT、TPOT、端到端延迟和每秒 token 数。

本课的张量写法沿用 PyTorch 约定：`(B, T, C)` 表示批量、序列长度、隐藏维度；`(H, T, D)` 表示头、序列长度、每个头的维度。你不需要事先会写 CUDA kernel，也不需要 GPU；但应当能在纸上写出 attention 的分数矩阵形状和 KV cache 的大小公式。若对 KV cache 本身还不熟，建议先回顾 `llm-inference-efficiency`；若对视觉 token 如何进入语言模型还不熟，建议先回顾 `llava-onevision`。

## 3. 核心概念与公式

### 3.1 KV cache 的显存公式

设序列长度为 $N_{\text{tok}}$，Transformer 层数为 $L$，KV 头数为 $H_{\text{kv}}$，每个头的维度为 $D$，每个元素的字节数为 $b$。每一层需要保存每个位置的 K 和 V 各一份，因此一份序列的 KV cache 大小为

$$
M_{\text{KV}} = 2 \, L \, H_{\text{kv}} \, D \, b \, N_{\text{tok}}.
$$

这里的因子 $2$ 经常被漏掉：K 和 V 是两份独立张量。使用 GQA 时，KV 头数 $H_{\text{kv}}$ 小于查询头数，不能把总查询头数直接代入。以本课实验模拟的 7B 级形状为例，$L=32$、$H_{\text{kv}}=8$、$D=128$、$b=2$，每个 token 占用 $2 \times 32 \times 8 \times 128 \times 2 = 131072$ 字节，即 $128$ KiB；一张 896 像素图片产生 1024 个视觉 token，再加 128 个文本 token，单条请求的 KV cache 约 144 MiB。这个数量级说明，高分辨率视觉输入会很快吃掉本可用于其它请求并发的显存。

### 3.2 视觉 token 数量

设图像高为 $H$、宽为 $W$，patch 边长为 $P$，空间合并的边长为 $m$（例如 $m=2$ 表示 $2 \times 2$ 邻域合并成一个 token），则视觉 token 数为

$$
N_{\text{vis}} = \left\lceil \frac{\lceil H/P \rceil \, \lceil W/P \rceil}{m^2} \right\rceil.
$$

以 $P=14$ 为例，$224 \times 224$ 图像有 $16 \times 16 = 256$ 个 patch，合并后为 64 个 token；$448 \times 448$ 为 256 个；$896 \times 896$ 为 1024 个。若不做合并，$336 \times 336$ 的 LLaVA 类输入则有 $24 \times 24 = 576$ 个视觉 token。分辨率、patch 大小和合并倍率共同决定视觉 token 预算；这类预算直接进入 KV cache 公式，也进入 prefill 的计算量。

### 3.3 分页、块表与注意力等价性

PagedAttention 不改变注意力的数学定义，只改变 KV cache 的存放方式。把每个序列的 KV cache 切成固定大小为 $B$ 个 token 的块；每个序列维护一张 block table，记录“逻辑第几个块”到“物理第几块”的映射。若用 $T$ 表示 block table，逻辑位置 $i$ 的物理槽位为

$$
\text{slot}(i) = T_{\lfloor i/B \rfloor} \cdot B + (i \bmod B).
$$

物理存储可以写成形状 `(L, 2, S, H_kv, D)` 的一张张量，其中 $S = N_{\text{blocks}} \cdot B$ 是总槽位数；逻辑上连续的 token 在物理上可以不连续。计算注意力时，kernel 按 block table 把 K、V 收集成完整的键值序列，再做

$$
\mathbf{o} = \mathrm{softmax}\left(\frac{\mathbf{q}\mathbf{K}^{\top}}{\sqrt{D}}\right)\mathbf{V}.
$$

因此分页路径与连续存储路径在数值上等价，差别在访存模式和碎片管理。分页把显存分配粒度从“整条序列”降到“一个块”：一个请求的浪费最多是最后一个块中未填满的位置。对于单个请求的朴素连续预留，如果为所有 $R$ 个请求都按最大长度 $L_{\max}$ 预留，而真实 token 数为 $n_r$，则浪费比例为

$$
w_{\text{naive}} = 1 - \frac{\sum_{r=1}^{R} n_r}{R L_{\max}}, \qquad
w_{\text{paged}} = 1 - \frac{\sum_{r=1}^{R} n_r}{\sum_{r=1}^{R} \lceil n_r/B \rceil B}.
$$

朴素方案同时存在“为未来 token 预留却暂时用不上”的预留浪费、按最大长度预留造成的内部碎片，以及先来后走留下的外部碎片。分页方案把外部碎片消除，只留下块内的少量内部碎片；代价是块表查找、分支和变长序列处理带来的 kernel 开销。

### 3.4 continuous batching 与调度指标

静态批处理（static batching）把一组请求放在一起，等这一批中最长的那条序列完成才换下一批；短请求会被长请求拖住，batch 内还会出现填充和空转。连续批处理（continuous batching）在每次迭代（iteration）后检查 batch：完成的请求立即离开，新到达且满足显存条件的请求立即加入，因此 batch 是动态的。它的核心指标可以写成

$$
\text{throughput} = \frac{\sum_r g_r}{T}, \qquad
\text{TTFT}_r = t_r^{\text{first}} - t_r^{\text{arrive}}, \qquad
\text{TPOT}_r = \frac{t_r^{\text{finish}} - t_r^{\text{first}}}{g_r - 1},
$$

其中 $g_r$ 是请求 $r$ 生成的 token 数，$T$ 是引擎总步数，TTFT 是首 token 延迟，TPOT 是后续每个 token 的平均延迟。吞吐高不等于体验好：增大 batch 通常提高 GPU 利用率和吞吐，却可能抬高排队时间、TTFT 和 TPOT。真实服务会在 SLO（例如 TTFT 和 TPOT 上限）下优化 goodput，而不是只看总吞吐。请求的输入、输出长度未知且随时变化，调度器还需要在显存不足时抢占（preempt）某些序列，等资源释放后再恢复。

### 3.5 prefill 计算量与量化

对于 prefill，计算量可以粗略拆成权重矩阵乘和注意力两部分：

$$
F_{\text{prefill}} \approx 2 N_{\text{param}} N_{\text{tok}} + 4 L N_{\text{tok}}^2 d_{\text{model}}.
$$

第一项随 token 数线性增长，来自各层线性投影；第二项随 $N_{\text{tok}}^2$ 增长，来自 $QK^{\top}$ 与注意力加权 $V$。在视觉 token 从 192 增加到 1152 时，本课实验里线性项仍占主导；当上下文更长时，二次项会变得越来越重要。量化则从字节数入手：KV cache 若从 FP16（$b=2$）变为 FP8（$b=1$），在相同 token 数下 KV 显存减半，理论上能容纳更多并发；权重从 FP16 变为 INT8 或 INT4 也能显著降低权重显存与带宽。但量化会引入误差，需要校准、合适的缩放因子和匹配的量化 kernel；模型精度、输出质量与吞吐收益必须在真实负载下评测，不能把“量化”直接等同于“免费加速”。

## 4. 模型结构 / 算法流程与数据流

从服务角度看，一次视觉问答请求的数据流可以概括为：

```text
image [3, H, W]
  -> resize / patchify -> patches [N_p, D_v]
  -> vision encoder -> visual features [N_p, D_v]
  -> projector / merge -> visual tokens [N_vis, d_model]
text ids [N_text]
  -> embedding -> text tokens [N_text, d_model]
concat -> hidden states [N_tok, d_model], N_tok = N_vis + N_text
  -> LLM prefill -> KV cache (L, 2, N_tok, H_kv, D) + first token
  -> decode loop -> KV cache 追加 -> next token
  -> detokenize -> answer
```

在具体张量上，prefill 会一次处理全部 prompt token，为每一层产生形状为 `(N_tok, H_kv, D)` 的 K 和 V；decode 每一步只输入一个新 token，查询形状为 `(H_kv, 1, D)`，它需要与全部历史 K、V 做注意力，输出形状为 `(H_kv, 1, D)`。分页存储时，物理张量形状是 `(L, 2, S, H_kv, D)`，每个序列的 block table 长度为 $\lceil N_{\text{tok}}/B \rceil$。块表只负责地址转换，不改变 query、key、value 的数值。

真实 vLLM 的系统结构可以按“调度器—KV cache 管理器—块引擎—GPU worker”理解。调度器决定每轮把哪些请求放进 batch，并为新增 token 申请逻辑块；KV cache 管理器维护 block table、空闲块池和引用计数，块引擎把物理显存划成固定大小的块；worker 执行模型计算并调用 PagedAttention kernel。引用计数和 copy-on-write 让同一请求的多个采样分支、beam 搜索分支或共享前缀可以复用物理块；当显存不足时，调度器按 FCFS 选择请求抢占，支持换出到 CPU 内存或丢弃后重算两种恢复方式。本课实现只保留了 block table、按需分配、释放和调度循环这些最小机制，没有实现引用计数、COW、抢占和真实 kernel。

## 5. 训练目标与推理流程

VLM 的训练通常分成视觉—语言对齐和视觉指令微调等阶段：视觉编码器（例如 CLIP 或 SigLIP）先学习图像表示，投影器把视觉特征映射到语言模型的隐藏空间，之后用图像—文本对和指令数据训练模型。无论阶段如何，语言部分的基本目标仍是自回归的下一 token 负对数似然：

$$
\mathcal{L} = -\sum_{t} \log p_\theta\left(y_t \mid y_{<t}, x_{\text{vis}}, x_{\text{text}}\right).
$$

训练时，完整序列可以并行送入，反向传播需要保存激活和梯度；视觉 token 的数量也会增加训练时的序列长度与显存开销。为了控制成本，实际工作会采用冻结视觉编码器、只训练投影器或部分层、调整图像分辨率或 token 合并等策略。推理则不同：只需要前向计算，不需要梯度，但要为每个请求长期保存 KV cache。

推理分为两个阶段。**prefill** 一次性并行处理用户 prompt（包括视觉 token），计算所有位置的 K、V 并写入 KV cache，同时得到第一个输出 token；这一步决定 TTFT，长 prompt 或高分辨率图像会让 prefill 的权重矩阵乘计算量显著增加。**decode** 每一步只输入上一个 token，复用历史 KV cache 计算下一个 token，是逐 token 的顺序过程；它偏向显存带宽受限，决定 TPOT 与总生成时间。PagedAttention 在 decode 时按块读取历史 KV，在 prefill 时按块写入新 KV；continuous batching 让不同阶段的请求可以共存于同一轮迭代。更进一步的系统还会使用 chunked prefill，把一个长 prompt 拆成多轮消化，以减少它对 decode 请求的阻塞；这是论文之后工程演进的方向之一。

部署目标不是单一指标，而是在延迟约束下最大化吞吐和可承载的并发。通常的组合是：用 TTFT 控制首字等待，用 TPOT 控制生成速度，用端到端延迟控制请求完成时间，用每秒 token 数或每秒请求数衡量吞吐，用满足 SLO 的 goodput 衡量服务质量。量化、视觉 token 预算、block 大小、并行度和调度策略都会改变这些指标，应该在同一硬件、同一工作负载和同一精度设置下比较。

## 6. 关键设计取舍与常见误区

1. **PagedAttention 并不减少注意力 FLOPs。** 它改变的是 KV cache 的存放和分配方式，注意力的数学定义没有变；收益主要来自更少的显存浪费、更大的可批处理规模和更灵活的共享。把 PagedAttention 当成 FlashAttention 那样的“注意力加速算法”是常见误解。

2. **块大小不是越小越好。** 小块减少内部碎片，但会带来更多 block table 查询、更多小块访存和更高的 kernel 调度开销；大块改善连续访存与并行度，却让最后一个块浪费更多显存。需要同时看碎片、kernel 效率和实际负载。vLLM 论文专门做了块大小的消融实验。

3. **预留最大长度简单但代价高。** 先按最大长度分配连续显存能把实现复杂度降到最低，却让输出长度未知的请求长期占着未用空间；压缩（compaction）在 KV cache 规模很大时也不现实。预测输出长度、按需扩展和分页管理各有适用场景。

4. **continuous batching 不是零成本。** 它需要维护请求状态、动态 block 分配、抢占与恢复，复杂度和调度开销都高于静态批处理；如果负载很轻或请求长度高度一致，静态批处理的收益可能有限。高负载下还要防止长请求或大量新请求造成不公平。

5. **分辨率与视觉 token 预算需要权衡。** 提高图像分辨率通常增加细节，但会成倍增加视觉 token、KV cache 与 prefill 计算；空间合并、动态分块、裁剪和 token 剪枝可以控制预算，却可能丢失小物体或文字信息。应按任务评测，而不是默认“越大越好”。

6. **量化不是免费加速。** KV 或权重量化能降低显存和带宽，但可能改变输出质量；需要校准数据、合理的量化粒度与后端 kernel 支持。不同硬件上，量化带来的实际加速可能被反量化开销抵消。应同时报告精度、延迟、吞吐和显存，而不是只报告模型文件变小。

7. **只看吞吐会掩盖延迟问题。** 把 batch 调到很大可能提高 tokens/s，却让 TTFT 和 TPOT 超出用户可接受范围；反过来，只追求单请求低延迟又会浪费 GPU 并行度。评测应给出延迟—吞吐曲线，或在固定延迟水平下比较吞吐。

8. **视觉编码器与重复图像前缀也要算成本。** 本课估算主要覆盖 LLM 侧的 KV cache 和 prefill，没有把视觉编码器的计算、权重、激活以及相同图片/前缀的缓存收益算进去。真实 VLM 服务中，图像预处理、编码器耗时和跨请求前缀复用都可能成为新的瓶颈或优化点。

## 7. 与本课机制实验的对应

`impl/run.py` 用 CPU 上的小规模模拟验证四组机制，完整输出见 [impl/results.md](impl/results.md)。第一组用两个交替分配的序列构造非连续 block table，检查分页读回的 K、V 与连续存储是否数值一致；实际输出中 A 的 block table 为 `[0, 1, 4, 5]`，最大绝对误差为 `0.00e+00`。第二组比较连续预留与分页分配：64 个请求、总长度 13616 个 token，连续方案按最大长度 1024 预留，需要 65536 个 token 槽位，即 8.00 GiB；分页方案只需 14096 个槽位，即 1.72 GiB。前者浪费比例为 0.792，后者块内碎片为 0.034。第三组用 48 个到达时刻、prompt 长度和生成长度各不相同的请求比较调度：连续批处理用 265 步，吞吐 6.823 token/步，平均 TTFT 62.90，平均端到端延迟 100.56；静态批处理用 388 步，吞吐 4.660 token/步，平均 TTFT 128.35，平均延迟 186.69，吞吐之比为 1.46，TTFT 之比为 0.49。第四组按图像分辨率、patch 与空间合并配置估算视觉 token 和资源：224 像素产生 64 个视觉 token，单请求 KV 为 24.0 MiB，8 GiB 预算下最多并发 341 张图，prefill 约 2707.3 GFLOPs；896 像素产生 1024 个视觉 token，KV 为 144.0 MiB，最多并发 56 张图，prefill 约 16823.8 GFLOPs。后者的视觉 token 是前者的 16 倍，但总 token 约为 6 倍、prefill 计算量约为 6.21 倍，因为文本 token 和线性项仍占一定比例。

这些数字是 toy 模拟器的输出，不是 GPU 实测，也不能与论文的 2–4 倍吞吐提升直接比较。第二、四组使用的是解析公式，假设显存预算、字节数和 FLOPs 估算都准确；第三组是离散时间模型，prefill 速度与 decode 速度被简化成固定步数，没有建模真实的 kernel 时间、批处理并行的效率变化、抢占和内存交换。第四组的 `max_images` 只按 LLM 侧 KV 预算计算，忽略了视觉编码器、模型权重、激活、碎片和吞吐需求；`prefill_flops` 也不包含视觉编码器的计算。它适合用来理解“为什么高分辨率图会把并发数压下去”，不能当作部署容量承诺。

没有模拟的部分同样重要：本课没有实现真实 CUDA kernel、block table 并行查询、引用计数与 copy-on-write、beam search 或 parallel sampling 的共享、抢占与重算、chunked prefill、视觉 token 剪枝和量化。这些正是 `real_practice` 要在真实 vLLM 和真实 VLM 上验证的内容。

## 8. 自测与论文阅读提示

读论文时，建议按“显存浪费—分页管理—共享机制—调度与评测”的顺序推进。先看第 1、2 节，弄清为什么连续预分配会在输出长度未知时产生内部碎片、外部碎片和预留浪费；再看第 3 节，用本课的公式亲手算一遍 KV cache，想一想 $2$、$H_{\text{kv}}$ 和 $b$ 分别来自哪里。接着重点读第 4.1 至 4.4 节：block table 如何把逻辑块映射到物理块，为什么注意力 kernel 不需要物理连续，parallel sampling 和 beam search 如何利用引用计数与 copy-on-write，共享前缀又是如何实现的。第 4.5 节讨论 FCFS、抢占、换出与重算，第 5、6 节则说明实现和评测；读评测时留意“在相同延迟下比较吞吐”的控制条件，区分论文实验与自己的 toy 结果。

可以带着以下问题阅读和自测：

1. 写出 KV cache 的字节数公式，说明 K、V、层数、KV 头数、head 维度和精度各自的作用；在 GQA 下为什么不能使用查询头数？
2. 为什么分页后注意力的数值结果不变？block table 的每一项存了什么，kernel 如何读取一个块中的 K、V？
3. 连续预留、分页分配、外部碎片、内部碎片分别指什么？为什么分页能把每条序列的浪费限制在一个块内？
4. parallel sampling 和 beam search 的共享模式有什么差别？引用计数和 copy-on-write 分别在什么时候起作用？
5. continuous batching 相比静态批处理改变了哪一级调度？它如何影响吞吐、TTFT、TPOT 和显存峰值？显存不足时 vLLM 如何处理？
6. 计算 448 像素、patch 14、merge 2 的视觉 token 数；若 KV cache 从 FP16 变为 FP8，并发上限会怎样变化？量化可能带来哪些代价？
7. 为什么论文报告 2–4 倍吞吐提升，而本课实验得到约 1.46 倍？两者分别测了什么、缺了什么，为什么不能直接比较？
8. 如果要把这套机制用于真实 VLM 服务，你会如何设计评测：选择什么模型与图片、怎样构造请求轨迹、比较哪些指标、如何保证公平与可复现？

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Efficient Memory Management for Large Language Model Serving with PagedAttention
- 作者：Woosuk Kwon 等
- 发表：SOSP 2023
- arXiv：<https://arxiv.org/abs/2309.06180>
- 本地英文原文：尚未下载（PDF 不提交到 Git）

### 1. 研究背景与问题

这篇发表于 SOSP 2023 的论文研究的是 LLM 服务系统，而不是视觉语言模型本身。之所以把它放在 VLM 部署课程中，是因为它解决了自回归推理最核心的资源问题：如何管理随生成过程不断增长、且长度无法事先知道的 KV cache。对 VLM 来说，视觉 token 会把 prompt 拉长到数百甚至上千个 token，KV cache 与 prefill 计算的压力只会更大，因此 PagedAttention 所代表的显存管理思想是理解 VLM 推理系统的基础。

LLM 服务按自回归方式逐个生成 token。为了避免在每个解码步重新计算历史 token 的键和值，系统会缓存每一层的 K、V，即 KV cache。缓存大小随序列长度和并发请求数线性增长。论文以 13B 参数的 OPT 模型为例：单个 token 的 KV cache 约为 800 KB，计算方式是 $2 \times 5120 \times 40 \times 2$ 字节；若序列长度达到 2048，单条请求的 KV cache 可达到 1.6 GB。在 40 GB 显存的 A100 上，13B 模型的权重约占 65% 的显存，KV cache 约占用 30%，是仅次于权重的第二大消耗。要提高吞吐，必须把足够多的请求放进同一个 batch；而 batch 的大小最终由 KV cache 能占用的显存决定，所以 LLM 服务本质上是访存受限的。

现有系统（论文主要比较 FasterTransformer 和 Orca）把一条请求的 KV cache 存放在连续显存中，并按该请求的最大可能长度预分配一整块空间。这种做法的根本问题是输出长度未知：请求实际可能只生成几百个 token，却长期占用按最大长度预留的空间。论文把浪费拆成三类：为未来 token 预留但暂时无法使用的 reserved 槽位；按最大长度预留造成的内部碎片；以及不同请求大小的连续块在反复分配、释放后形成的外部碎片。论文的剖析显示，现有系统中真正用来保存 token 状态的 KV cache 内存只有 20.4% 到 38.2%，也就是 60% 到 80% 的显存被浪费或无法及时复用。除此之外，连续存储也无法表达共享：parallel sampling、beam search 和公共前缀本可以复用同一份 KV，但在“每个序列独占一块连续空间”的设计下，只能复制或重新计算。

因此论文要回答的问题是：能否在不让模型精度受损、也不改变注意力数学的前提下，重新设计 KV cache 的存储与调度，使系统在同样的延迟水平下容纳更多请求、支持更复杂的解码算法，并把显存浪费降到接近零？作者从操作系统的虚拟内存与分页机制中获得灵感：如果把 KV cache 切成固定大小的块，用页表把逻辑块映射到非连续的物理块，就可以按需分配、按块回收、按块共享。这一想法最终发展成 PagedAttention 算法和 vLLM 服务系统。

### 2. 核心贡献

论文的第一项贡献是系统地识别并量化了 LLM 服务中的显存管理问题。作者指出，连续预分配、最大长度预留和分配器碎片共同限制了 batch 大小；仅提升调度粒度（例如 Orca 的迭代级调度）并不能解决显存浪费。论文用测量结果展示了现有系统 KV cache 的低有效利用率，并把问题归结为“碎片 + 预留 + 无法共享”三部分。

第二项贡献是提出 PagedAttention。它把每个序列的 KV cache 划分为固定大小为 $B$ 个 token 的 KV block，用 block table 记录逻辑块到物理块的映射；物理块不需要连续，kernel 在计算注意力时按块读取 K、V。这样，显存分配从“整条序列”变成“按需的块”，外部碎片被消除，内部碎片最多限制在最后一个块；同时 block table 也让不同序列共享物理块成为可能。注意力公式本身没有改变，因此不会因为分页而改变模型语义。

第三项贡献是设计并实现了 vLLM。它是一个面向 LLM 的分布式服务引擎，包含集中式调度器、KV cache 管理器、block engine 和 GPU worker。调度器按迭代级别选择要执行的请求，KV cache 管理器负责逻辑块、物理块、block table 与引用计数，block engine 管理 GPU 上的物理块空间。vLLM 支持 parallel sampling、beam search、共享前缀等需要复杂共享模式的解码场景，也实现了在显存不足时的抢占、换出到 CPU 内存和重算等恢复机制。

第四项贡献是通过大量系统实验验证了上述设计。论文在 OPT 13B、66B、175B 和 LLaMA 13B 等模型上，比较 vLLM 与 FasterTransformer、Orca 等基线，报告了在相同延迟水平下最高 2 到 4 倍的吞吐提升，且提升在更长序列、更大模型和更复杂解码算法下更明显。论文还通过内存浪费分析、块大小消融、kernel 微基准以及 swapping 与 recomputation 的对比，解释了收益来自哪里。vLLM 的代码以开源形式发布，这也推动了它后来成为 LLM 推理的重要基础设施。

### 3. 方法与结构

#### 3.1 PagedAttention：在非连续块上做注意力

PagedAttention 把序列的 KV cache 切成大小为 $B$ 的块。第 $j$ 个逻辑块包含第 $(j-1)B+1$ 到 $jB$ 个位置的键和值，记为 $K_j$、$V_j$。每个逻辑块通过 block table 映射到一个物理块，物理块可以分散在显存任意位置。给定查询 $q_i$，对第 $j$ 个块计算注意力分数，并在所有块之间做归一化：

$$
A_{ij} = \frac{\exp(q_i^{\top} K_j / \sqrt{d})}{\sum_{t=1}^{\lceil i/B \rceil} \exp(q_i^{\top} K_t \mathbf{1} / \sqrt{d})},
\qquad
o_i = \sum_{j=1}^{\lceil i/B \rceil} V_j A_{ij}^{\top}.
$$

其中 $A_{ij}$ 是查询 $i$ 对第 $j$ 个块内各位置的注意力权重行向量，$\mathbf{1}$ 是全一向量。这个公式与普通注意力的区别只在于：K、V 是按块分别读取的，而不是从一段连续内存中一次性取得。论文的 kernel 会在需要时查 block table、把不同物理块中的 K、V 搬运到计算逻辑中；因为每个块仍保存多个 token，kernel 可以在块内部并行，减少块表查询和分支的相对开销。

#### 3.2 KV cache 管理器与 block table

vLLM 的显存管理可以类比操作系统的虚拟内存：逻辑块像虚拟页，物理块像物理页框，请求像进程，token 的 KV 像字节。一个请求的 KV cache 被表示为一串逻辑块，按从左到右的顺序填充；最后一个逻辑块中未填满的位置预留给后续生成。在 GPU 上，block engine 先申请一大段连续显存并把它切成物理块；KV cache 管理器维护每个请求的 block table，每个表项记录对应的物理块编号以及已填充位置数。

预填充时，系统只为一个 prompt 实际需要的 token 数分配块。例如 prompt 有 7 个 token、块大小为 4，就需要 2 个逻辑块；这 2 个块可以映射到任意空闲的物理块。生成阶段跨过块边界时再申请新物理块；请求结束后，所有物理块被回收。因为块按顺次填充、只有当前块填满才申请下一块，每条序列最多只会在最后一个块浪费不到一个块的空间。这正是论文所说“接近零浪费”的来源，也是它相对“按最大长度预留”的根本改进。

#### 3.3 内存共享：引用计数、copy-on-write 与复杂解码

PagedAttention 让物理块可以被多个逻辑块指向，从而支持同一请求内多个输出序列的共享。实现上，每个物理块维护一个引用计数，表示有多少条逻辑序列正在使用它。当某条序列需要修改一个引用计数大于 1 的块时，系统不能直接覆盖共享内容，而是先分配一个新物理块、复制旧块内容，再让该序列指向新块并降低旧块的引用计数；这与操作系统的 copy-on-write 相同。

**parallel sampling** 从一个 prompt 采样多个回答时，不同样本共享 prompt 的 KV。论文的实验中，prompt 部分约占该场景 KV cache 内存的 12%，因此可以直接节省这部分重复存储；随着样本在生成阶段分叉，只有最后一个共享块在写入时触发复制。**beam search** 的共享更复杂：不同 beam 不仅共享 prompt，还可能共享生成过程中的若干前缀块；beam 被淘汰时，对应的物理块会被释放，引用计数降为零的块回收，新候选再申请块。论文指出，在某些设置下 beam search 最多可节省约 55% 的 KV cache 内存。**共享前缀** 则是服务提供方预先把系统提示或固定指令的 KV 块保留下来，请求只需映射到这些块，并只对真正的任务输入做 prefill。

共享机制把 KV cache 从“每条序列独占连续空间”变成“通过 block table 间接寻址的物理块集合”。这使 attention kernel 只需要看到物理块编号，不必感知跨序列的共享结构，因此不同解码方式可以在同一个 batch 中混合执行。

#### 3.4 调度、抢占与恢复

vLLM 采用 first-come-first-serve（FCFS）调度：先到先服务，并在需要抢占时优先保留最早到达的请求、抢占最晚到达的请求，以保证公平并避免饥饿。多个 beam 或并行样本组成一个 sequence group，系统以组为单位抢占和调度，因为组内可能存在块共享。当显存不足时，论文采用 all-or-nothing 的驱逐策略：要么驱逐整个序列的全部块，要么一个都不驱逐。

恢复被抢占的序列有两种方式。**Swapping** 把被驱逐的 KV 块 copy 到 CPU 内存，并在需要时换回 GPU；vLLM 在 CPU 侧也维护块分配器，swap 空间的规模受 GPU 端 KV 内存大小约束。**Recomputation** 则直接丢弃被抢占序列的 KV，等它再次被调度时重新做 prefill；论文指出，重新计算时可以把已经生成的 token 拼回 prompt，一次前向产生所需 KV，因此重算延迟可能显著低于按原路径逐 token 重算。两种方式谁更快取决于 CPU 与 GPU 之间的带宽、GPU 的计算能力以及序列长度，论文在消融实验中做了比较。

#### 3.5 系统结构与分布式执行

vLLM 的中央调度器协调所有 GPU worker；KV cache 管理器根据调度器指令管理 GPU 上的物理块，并在需要时管理 CPU 上的交换空间。多个 GPU worker 通过并行方式承载模型和 KV cache，从而支持超过单卡容量的模型。论文的实现包括与 PagedAttention 协同设计的块引擎、内存分配器、请求调度器以及 CUDA kernel；其中 kernel 需要处理 block table 查询、动态变化的序列长度和多余的 branch，论文通过 kernel 级优化来降低这些开销。系统支持多个请求共享权重但各自拥有不同的 KV 布局，这也是它能够把不同长度的请求放进同一个 batch 的前提。

### 4. 数据、训练与实验设置

这是一篇系统论文，不包含模型训练或新数据集构建。论文的“数据”是用于构造推理工作负载的文本：作者基于 ShareGPT 和 Alpaca 数据集合成请求，这两个数据集包含真实 LLM 服务中的输入与输出文本，因此能反映用户请求在 prompt 长度、输出长度和多样性上的分布。论文改变请求到达率、输入输出长度和瓶颈条件，以观察不同负载下的内存占用与延迟。

实验模型包括 OPT 13B、OPT 66B、OPT 175B 和 LLaMA 13B。服务配置在论文的表 1 中给出：13B 使用单张 A100（40 GB）GPU，权重约 26 GB，可用于 KV cache 的内存约 12 GB，最多约 15.7K 个 KV 槽位；66B 使用 4 张 A100（总显存 160 GB），KV cache 约 21 GB，最多约 9.7K 个槽位；175B 使用 8 张 A100-80GB（总显存 640 GB），权重约 346 GB，KV cache 约 264 GB，最多约 60.1K 个槽位。实验在 Google Cloud 的 A2 实例上进行，使用 NVIDIA A100 GPU。

基线有两个主要系统。**FasterTransformer** 是当时的分布式推理引擎，采用静态批处理，并使用与现有系统类似的连续 KV cache 管理；**Orca** 是提出 iteration-level scheduling 的高性能 LLM 服务系统。由于 Orca 当时未公开发布，论文按论文描述实现了自己的 Orca 版本，并设置了不同的内存预留策略（例如按最大长度、按 2 的幂次预留和使用 oracle 输出长度）来考察碎片和预留的影响。所有系统在相同模型、相同硬件和相同输入下比较。

评价指标包括吞吐（每秒请求数或每秒 token 数）、端到端延迟、首 token 延迟、请求到达率、KV cache 内存使用和内存浪费比例。论文先做基本采样场景的内存剖析，再测试 parallel sampling、beam search、共享前缀和 chatbot 等更复杂的解码与工作负载；消融实验覆盖块大小、kernel 微基准，以及 swapping 与 recomputation 的速度比较。为了避免“用延迟换吞吐”，论文在相同或可控的延迟约束下比较吞吐，并通过请求到达率扫描展示性能曲线；这也是其“2 到 4 倍吞吐提升”结论的测量基础。

### 5. 主要结果与证据

论文最直接的证据来自 KV cache 内存剖析。现有系统在实验中只有 20.4% 到 38.2% 的 KV cache 内存真正用于保存 token 状态，其余被预留、内部碎片和外部碎片占用；vLLM 通过分页管理把浪费限制在每条序列最后一个块的未填满位置，从而实现了接近零浪费。这个结果支撑了论文的核心论点：显存碎片不是实现细节，而是限制 batch 大小和服务吞吐的主要瓶颈。

在吞吐方面，论文报告 vLLM 在相同延迟水平下，相比 FasterTransformer 和 Orca 等最先进系统最高可提升 2 到 4 倍；当序列更长、模型更大或解码算法更复杂时，提升更明显。原因并不在于 PagedAttention 减少了注意力的计算量，而在于更少的内存浪费允许同时调度更多请求，让 GPU 的计算单元保持忙碌。在某些 chatbot 或长 prompt 场景中，论文还报告了更高的请求率倍数；不同配置的具体数字应在论文的相应图表中核对，不能脱离模型、硬件和负载条件单独引用。

内存共享的实验进一步说明了分页的价值。在 parallel sampling 中，同一请求的多个样本可以共享 prompt 的 KV，论文指出 prompt 部分在其实验设置中约占该场景 KV cache 内存的 12%；在 beam search 中，不同 beam 可以共享 prompt 和部分生成前缀，论文报告在某些配置下最多可节省约 55% 的 KV cache 内存。这些节省不是模型层面的压缩，而是同一份物理块被多个逻辑块引用、在需要写入时再通过 copy-on-write 分离带来的。

消融实验补充了设计边界。块大小过小会降低 kernel 对 GPU 的利用率，因为每次块表查询、分支和小块访问的开销占比上升；块大小过大则会增加最后一个块的内部碎片和无效显存占用。论文通过块大小实验寻找两者的平衡。kernel 微基准表明，PagedAttention 需要在常规注意力之外承担 block table 查询、可变长度处理和额外分支的开销，但通过 kernel 优化可以把这部分代价控制在可接受范围。抢占方面，swapping 与 recomputation 没有绝对的快慢关系：当 CPU-GPU 互联带宽高、模型计算相对较慢时，换出再换回可能更划算；在其它条件下，重新计算可能更快，因此系统需要根据硬件条件选择或组合两种恢复方式。

最后，论文展示了 vLLM 支持 175B 级模型在 8 张 A100-80GB 上服务的能力，并通过分页管理在不同模型规模、不同请求到达率下维持较高的吞吐。需要记住，这些实验验证的是 LLM 文本服务场景，并没有涉及视觉编码器、图像预处理或视觉 token；但其中“把显存管理抽象成块和 block table”的思想可以直接迁移到 VLM 服务，因为视觉 token 只是让序列变得更长、KV cache 压力更大。

### 6. 局限与影响

PagedAttention 的收益来自显存管理，但它并没有消除注意力的计算复杂度。注意力的注意力矩阵仍然随序列长度呈平方增长，长上下文下的计算和显存带宽开销依然存在；PagedAttention 解决的是“历史 KV 怎么存、怎么分配、怎么共享”，不是“如何减少要存的 KV 或减少注意力计算”。因此它常与 FlashAttention、GQA、KV 量化、块稀疏注意力等技术正交组合，不能单独解决所有长上下文问题。

分页本身也不是零开销。kernel 需要遍历 block table、处理非连续块的访存和动态长度，这带来额外的地址计算、分支和访存不连续性；块大小和 kernel 实现会显著影响实际性能。如果块太小，块表查询和 kernel 调度开销变大；块太大，内部碎片增加。训练完成后的模型本身不受影响，但服务系统需要针对硬件和负载调参。

在共享语义上，论文实现的主要是同一请求内部的共享（parallel sampling、beam search）以及由服务提供方预先保留的共享前缀。它没有提供后来 vLLM 的 automatic prefix caching：即对任意用户请求的相同前缀自动做哈希、缓存与复用。论文也没有讨论多租户隔离、优先级和 SLO 感知的调度；其调度策略是 FCFS，在混合长短请求和不同延迟目标时未必最优。抢占会带来换出、换回或重算成本，显存不足时被抢占的请求会经历额外延迟；论文虽然比较了两种恢复方式，但没有给出适用于所有场景的统一策略。

论文的实验范围主要是单台模型服务器上的 OPT 与 LLaMA 模型，使用 ShareGPT 和 Alpaca 合成的负载，没有覆盖真实生产环境中的开放域流量、严格的在线 SLA，也没有系统评估模型输出质量（论文强调分页不改变注意力数学，因此不引入模型精度损失）。它也没有处理视觉输入、视觉编码器、图像 token 压缩、多模态请求的预处理与调度，更没有涉及权重量化、KV cache 量化以及 chunked prefill 等后来成为推理系统标准组件的技术。此外，PagedAttention 的原始实现高度依赖 CUDA kernel 和 NVIDIA GPU，跨硬件平台的可移植性也是后续工作需要解决的问题。

尽管有这些局限，这篇论文的影响非常大。vLLM 成为开源 LLM 推理的事实标准之一，PagedAttention 的“逻辑块—物理块—block table”抽象被后续系统广泛借鉴，例如对前缀缓存、beam 搜索和并行采样的支持；它也让“显存管理是 LLM 服务的第一性问题”成为系统研究共识。对 VLM 部署而言，这篇论文提供的不是某个视觉模型的具体配置，而是一套把 KV cache 视为可管理资源、把请求调度与内存分配协同设计的思维方式；后续的 VLM 推理系统可以在这个基础上进一步处理视觉 token 预算、视觉编码器成本和跨请求的图像/前缀共享。

### 7. 阅读路线与思考题

建议先读摘要和第 1 节，抓住“KV cache 巨大、碎片和预留浪费限制 batch 大小”这条主线；然后读第 2 节，特别是 2.2 和 2.3 关于 prefill、decode 与 iteration-level scheduling 的说明，理解为什么单靠调度无法突破显存瓶颈。第 3 节是问题定义，读的时候请把 reserved、internal fragmentation、external fragmentation 三种浪费分别对应到图 3 中的具体空间。第 4.1 节给出 PagedAttention 的块级公式和图 5，建议自己画一遍“一个 7-token prompt 映射到两个物理块，然后生成新 token 时跨块”的过程；第 4.2 至 4.4 节依次解释 KV cache 管理器、并行采样、beam search 和共享前缀；第 4.5 节讨论 FCFS、抢占、swapping 和 recomputation，第 5 节是实现细节，第 6 节是实验。阅读第 6 节时，重点看内存浪费图、吞吐—延迟曲线和三个消融实验，注意作者如何保证与基线在相同延迟下比较。

可以带着以下问题阅读，并在读完后尝试脱离论文回答：

1. 为什么现有系统按最大长度预留连续显存会造成 60% 到 80% 的浪费？reserved、内部碎片和外部碎片各自的产生时机和生命周期是什么？
2. PagedAttention 的 block table 解决了什么问题？为什么逻辑上连续的 KV 可以在物理上不连续，attention 数值仍然不变？
3. 如果一个序列的 prompt 有 7 个 token、块大小为 4，它需要几个逻辑块？生成到第 8 个 token 时会发生什么？请用 block table 描述。
4. 引用计数和 copy-on-write 在 parallel sampling 和 beam search 中分别如何工作？为什么需要 sequence group 的概念？
5. 论文为什么把调度粒度放在 iteration 级别，而不是 request 级别？continuous batching 与 Orca 的调度有什么关系，vLLM 的新增贡献在哪里？
6. vLLM 在显存不足时有哪些恢复方式？swapping 和 recomputation 的成本分别受什么因素影响？FCFS 的公平性有什么代价？
7. 论文的 2 到 4 倍吞吐提升是在什么条件下测得的？如果没有相同的延迟约束，这个结论是否仍然成立？
8. PagedAttention 能否直接解决长上下文或 VLM 的问题？请从注意力计算、显存管理、量化、视觉 token 预算、视觉编码器成本等角度分别讨论，并说明本课 toy 实验能验证什么、不能验证什么。

## 扩展论文

- [PagedAttention 原始论文（SOSP 2023）](https://arxiv.org/abs/2309.06180)
- [Orca: A Distributed Serving System for Transformer-Based Generative Models（OSDI 2022）](https://arxiv.org/abs/2206.01603)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [LLaVA-OneVision: Easy Visual Task Transfer](https://arxiv.org/abs/2408.03326)
- [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191)

## 官方资源

- [vLLM 官方仓库](https://github.com/vllm-project/vllm)
- [vLLM 官方文档](https://docs.vllm.ai/)
- [论文 DOI（SOSP 2023）](https://doi.org/10.1145/3600006.3613165)

## 学习仓库与补充资料

- [vLLM 官方文档：PagedAttention 与调度](https://docs.vllm.ai/)
- [Qwen2-VL 官方仓库](https://github.com/QwenLM/Qwen2-VL)
- [LLaVA-OneVision / LLaVA-NeXT 官方仓库](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [Hugging Face Text Generation Inference](https://github.com/huggingface/text-generation-inference)

## 读完要能回答

1. 写出 KV cache 字节数公式，解释 K/V、层数、KV 头数、head_dim 和精度各自的作用；在 GQA 下为什么不能使用查询头数？结合本课 7B 级 GQA 配置计算 bytes_per_token。
2. PagedAttention 为什么在 block table 非连续时仍与连续注意力数值等价？block table 的每个表项记录什么，kernel 如何按块读取 K/V？
3. 连续预留的内部碎片、外部碎片和预留浪费分别是什么？分页为什么能把每条序列的浪费限制在一个块内？本课的 0.792 和 0.034 分别衡量了什么？
4. parallel sampling 与 beam search 的 KV 共享模式有何不同？引用计数和 copy-on-write 分别在什么时候触发？为什么需要 sequence group？
5. continuous batching 相比 static batching 改变了哪一级调度？它如何影响吞吐、TTFT、TPOT 和峰值显存？显存不足时 vLLM 如何抢占、换出和重算？
6. 计算 448x448、patch 14、merge 2 时的视觉 token 数；若分辨率提高到 896，或 KV cache 从 FP16 改为 FP8，KV 显存与并发上限会如何变化？
7. 视觉 token 预算、KV 量化、block 大小与视觉编码器成本如何共同影响吞吐和延迟？为什么论文的 2–4 倍提升不能直接套用到 VLM 或本课 toy 实验？

## 机制实验（本地可跑）

在单进程 CPU 上用 PyTorch 模拟 PagedKVCache 与连续批处理：验证 block table 非连续映射与 dense attention 的数值等价，对比连续预留与分页分配的 KV 显存浪费，比较 continuous/static batching 的吞吐与 TTFT，并按图像分辨率、patch 与空间合并倍率估算视觉 token、KV 显存、并发图片数和 prefill 计算量。运行 python courses/electives/07-systems/50-vlm-deployment/impl/run.py，无需权重或网络。

## 真实任务（作品集）

在单卡 GPU 上用 vLLM 部署一个真实 VLM（如 Qwen2-VL-7B 或 LLaVA-OneVision-7B 级别），用公开图片与文本构造固定请求 trace，测量并比较：不同图像分辨率、动态分块或 merge 配置带来的视觉 token 预算变化；continuous batching 与固定小 batch 或静态基线的吞吐、TTFT、TPOT、峰值显存；开启或关闭 KV cache 量化（若后端支持）及不同权重精度下的质量、延迟与显存；必要时比较同一图片前缀的跨请求复用。记录模型与 vLLM 版本、dtype、GPU、seed、请求轨迹和失败样例，报告延迟—吞吐曲线与 SLO 下的 goodput，不要声称复现论文数字。

## 完成标准

- [ ] 能推导 KV cache 字节数公式，解释 K/V、层数、KV 头数、head_dim、精度与 GQA 的作用，并据此估算视觉请求的显存。
- [ ] 能说明 PagedAttention 的 block table、逻辑块/物理块映射和分页注意力的数学等价性，并解释碎片与浪费比例。
- [ ] 能区分 continuous batching 与 static batching，定义 TTFT、TPOT、吞吐与 goodput，并解释抢占、换出与重算的代价。
- [ ] 能计算不同分辨率、patch 与 merge 配置下的视觉 token，分析视觉 token 预算、KV 量化、block 大小与视觉编码器成本对吞吐和延迟的影响。
- [ ] 能跑通 impl/run.py，正确报告可复现指标，并诚实区分论文结论、toy 机制模拟与真实 GPU 实验。

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：49 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票](../../06-reasoning/49-multimodal-reasoning/README.md) · [下一站：51 · 领域应用与多语言 →](../../08-domain/51-domain-multilingual/README.md)
