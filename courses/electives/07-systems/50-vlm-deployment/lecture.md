# 50 · VLM 部署与推理系统 知识点与原理讲解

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
