# 13 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**Perceiver: General Perception with Iterative Attention**

> **提示**：本课既服务 Flamingo/BLIP-2，也为后面 Q-Former、Perceiver Resampler 和长视频 token 压缩打基础。

## 先修

11 · CLIP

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

多模态模型的核心设计之一是“模态在哪里融合”：早融合（token 拼接）、晚融合（各自编码后比较）还是交叉注意力/潜变量瓶颈。Perceiver 用少量 latent token 统一处理不同长度和模态的输入，是理解 Flamingo/Perceiver Resampler 的桥梁。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

多模态模型绕不开一个问题：不同模态的信息到底在哪一步融合？早融合把图像 token 和文本 token 拼成一个序列，交给统一的 Transformer，交互最充分，但序列变长后注意力代价按 token 数的平方增长。晚融合让两条塔各自编码成向量，最后拼接或点积，计算便宜，但错过了 token 级的细粒度对应。还有一类做法是交叉注意力：一种模态作为 query，去读另一种模态的 key/value。Perceiver 进一步提出用少量可学习的 latent token 反复读取任意长度、任意模态的输入，把“输入规模”和“模型内部计算规模”解耦。

本课要回答：这几种融合方式各付出什么代价、交换到什么信息；latent bottleneck 为什么能用固定长度表示任意模态；当 query 远少于 key/value 时瓶颈在哪；以及这些机制如何迁移到 Flamingo 的 Perceiver Resampler 与 BLIP-2 的 Q-Former。

## 2. 前置知识

- 注意力：$\mathrm{Attn}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d})V$。$Q\in\mathbb{R}^{T_q\times d}$，$K,V\in\mathbb{R}^{T_k\times d}$，输出 $T_q\times d$。
- 多头注意力：把维度拆成若干头并行计算，再拼接投影。
- Transformer block：LayerNorm → 注意力 → 残差，再接 LayerNorm → FFN → 残差。
- 交叉注意力：$Q$ 与 $K,V$ 来自不同序列或不同模态，序列长度也可以不同。
- 计算复杂度：$T_q\times T_k$ 的注意力矩阵；$T_q$ 小、$T_k$ 大时主要开销来自 $QK^\top$。
- 嵌入与 token：一个 $N$ 个 token、每 token $d$ 维的序列，形状为 $N\times d$。

## 3. 核心概念与公式

设图像 token 为 $X\in\mathbb{R}^{N\times d}$，文本 token 为 $Y\in\mathbb{R}^{M\times d}$。三种典型融合：

- 早融合：把 $X,Y$ 拼成 $(N+M)\times d$ 送入自注意力。每层代价 $\mathcal{O}((N+M)^2d)$，模态差异交给注意力自己学。
- 晚融合：分别池化成向量 $\mathbf{x},\mathbf{y}$，成为 $2d$ 维拼接或求相似度；没有 token 级交互。
- 交叉注意力（co-attention 的一种方向）：以文本为 query 读图像，$\mathbf{q}\in\mathbb{R}^{M\times d}$ 产生 $\mathcal{O}(MNd)$ 的权重矩阵，得到 $M\times d$ 输出。反向再算一次就是双向 co-attention，代价翻倍。

Perceiver 用 $L$ 个可学习 latent $Z\in\mathbb{R}^{L\times d}$ 反复做“latent 读输入”和“latent 内部自注意力”：

$$
Z \leftarrow Z + \mathrm{Attn}(Z, X, X),\qquad
Z \leftarrow Z + \mathrm{Attn}(Z, Z, Z)
$$

其中 $X$ 是拼接了模态与位置编码后的全部输入 token。每层的注意力代价是 $\mathcal{O}(NLd)$ 加 $\mathcal{O}(L^2d)$。只要 $L$ 固定，输入再长，模型内部自注意力的成本也不增长，这就是 latent bottleneck 的由来。Perceiver 文献还强调用少量 latent 并通过多层迭代反复读取输入，使感受野随层数扩大，而不用一次性面对超长输入。

## 4. 模型结构 / 算法流程与数据流

本课的 `core.py` 同时实现了三种方案，便于在同一个合成任务上比较：

```text
图像 token (B,2,8)   文本 token (B,2,8)
  → ModalityEmbedder：线性投影到 d_model + 位置编码 + 模态编码
早融合：cat → (B,4,32) → TokenSelfAttentionBlock ×2 → 平均池化 → Linear → (B,C)
晚融合：各自先对 token 取均值 → 两条 MLP → 拼接 (B,2h) → Linear → (B,C)
Latent：拼接所有 token → 可学习 latents (B,L,32)
         → PerceiverBlock ×2（cross-attn 读输入 + self-attn + FFN）
         → 展平 → Linear → (B,C)
```

`ModalityEmbedder` 给每种模态单独的可学习位置表和模态向量，避免把图像位置与文本位置混用；`MultiheadAttention` 是手写多头注意力，按 `(B,H,T,D)` 组织；`PerceiverBlock` 的 cross 注意力和 self 注意力的 query 来源不同，这是理解 Flamingo Resampler 的关键。

合成任务的设计很巧妙：图像第 0 个 token 是位置 $p$ 的 one-hot，文本第 $p$ 个 token 是一个比特，标签等于该比特。也就是说，分类答案只能通过“从图像找到位置 $p$，再从文本取出该位置的比特”得到，任何单一模态都不够，必须发生跨模态交互。若模型忽略某一路或没有对齐，准确率只能接近随机。

## 5. 训练目标与推理流程

训练目标就是分类交叉熵：给定 $B$ 个样本，模型输出 $(B,C)$ 的 logits，与标签比较。训练时端到端更新所有参数。推理阶段使用前向结果取 argmax，没有额外流程。因为任务是二分类性质的合成指针任务，随机猜测接近 50%，不是 10 类随机水平。

本课实测结果如下（不同方案在同一数据与预算下）：

- `early_concat`：17,986 参数，测试准确率 1.000。
- `late_fusion`：4,834 参数，测试准确率 0.494。
- `latent_bottleneck`：L=1、2、4、8、16 时参数分别约 26,626 / 26,754 / 27,010 / 27,522 / 28,546，测试准确率均为 1.000。

早融合与 latent bottleneck 都能解决需要跨模态组合的任务，晚融合因两条分支各自池化、缺少 token 级交互而接近随机。latent 数增加时参数量缓慢上升，准确率不降，说明少量 query 已能承载任务所需的信息。这些数字只用于检查机制是否正确，不代表论文规模下的结论。

## 6. 关键设计取舍与常见误区

第一，不要以为“晚融合一定差”。在模态独立、任务可以分解时，晚融合便宜且稳健；只有在任务要求 token 级对应、组合推理或细粒度对齐时，早融合/交叉注意力才体现优势。

第二，latent bottleneck 的瓶颈是 query 数而非输入长度。Query 少，输入长时，计算确实省了，但信息被压缩进固定长度，细节可能丢失；query 多则表达能力提升、代价也上升。本课通过改变 L 观察参数量与效果，正是在看这个权衡。注意输入 token 数增加时，每层 cross-attention 的 $QK^\top$ 计算仍随 $N$ 线性增长，只是不进入 $N^2$ 自注意力。

第三，模态编码与位置编码不能省。若把图像和文本直接拼接而不加模态标识，模型要靠内容区分来源；加入 modal embedding 能减少歧义。Flamingo 等后续工作还使用 modal dropout / aligned modality dropout：训练时随机丢弃某个模态或成对丢弃，迫使模型在缺模态时也能工作，并缓解模态间偏置。

第四，co-attention 与 cross-attention 的差别在双向性。单方向是最省的结构，但信息只从被查询方流向 query；双向 co-attention 表达力更强、显存更高。ViLBERT、LXMERT 这类工作属于 co-attention 家族。

第五，可学习 query 的初始化要小。若 latent 初始方差过大，训练初期所有注意力会趋同，导致多个 query 学到重复内容；本课用 $\mathcal{N}(0,0.02^2)$ 初始化。Query 之间的自注意力让它们分工，只保留 cross-attention 会让多个 query 独立读同一批 token，缺乏协调。

## 7. 与本课机制实验的对应

`impl/core.py` 的类按数据流排列：`MultiheadAttention` 手写多头注意力（投影、分头、缩放点积、拼头）；`ModalityEmbedder` 把两种 token 投到同一维度并加位置与模态编码；`TokenSelfAttentionBlock` 是 Pre-LN 的 Transformer 块；`EarlyFusion` 拼接后堆叠自注意力并平均池化；`LateFusion` 先池化再拼接；`PerceiverBlock` 实现 `latents = latents + cross_attn(norm1(latents), tokens, tokens)`，再做 latent 自注意力与 FFN 残差；`LatentBottleneckFusion` 维护可学习 latents 和 `latent_pos`，并用 `nn.Linear(d_model * n_latents, n_classes)` 读全部 latent。

`run.py` 还打印形状：图像 `(4,2,8)`、文本 `(4,2,8)`、早融合拼接后 `(4,4,32)`、latent `(4,8,32)`，帮助核对张量维度的变化。可自行扩展的消融包括：改变 query 数 $L$、移除 latent 自注意力、替换为单向交叉注意力，观察合成任务是否仍能满分。这些实验不做论文规模的复现，而是定位“哪种结构造成哪种失败”。

## 8. 自测与论文阅读提示

用课程问题自测：早融合、晚融合、co-attention、cross-attention 在计算量与信息交互上的取舍；latent array 为什么能处理任意模态与长度；query 数量远小于 key/value 时瓶颈在哪里；Flamingo 的 Resampler 与 gated cross-attention 为什么可以冻结 LLM；modal dropout / aligned modality dropout 解决什么问题。再补充：如果输入 token 长度翻倍，三种方案的显存和 FLOPs 如何变化？

阅读 Perceiver 论文时，先看结构图区分 cross-attention 与 latent self-attention，再看迭代深度和参数共享的设计，最后留意作者报告的参数量—精度权衡。扩展阅读可选 ViLBERT、LXMERT 了解 co-attention 的两阶段结构，也可直接看 Flamingo 论文的 Perceiver Resampler 小节，把本课的 `PerceiverBlock` 对应过去。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Perceiver: General Perception with Iterative Attention
- 作者：Andrew Jaegle, Felix Gimeno, Andrew Brock, Andrew Zisserman, Oriol Vinyals, João Carreira
- 发表：ICML 2021（2021）
- arXiv：<https://arxiv.org/abs/2103.03206>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only multimodal-fusion --papers`）

### 1. 研究背景与问题

多模态融合一直面对一个结构性矛盾：早融合把不同模态的 token 拼成一个长序列交给 Transformer，交互最充分，但自注意力代价按 token 数的平方增长；晚融合各自编码成向量后再拼接或求相似度，计算便宜，却丢掉了 token 级的细粒度对应；交叉注意力让一种模态查询另一种模态，能部分兼顾两者，却仍要为每个输出位置读取长输入，而且通常要为不同模态设计不同的编码器。图像领域的卷积网络、音频领域的谱图模型、点云领域的专用网络都带着强烈的模态先验，难以用同一个架构处理视觉、听觉、视频等差异巨大的信号。

Perceiver 提出的问题是：能否只使用 Transformer 式的注意力，尽量少假设输入的结构，直接接受几十万个原始像素、音频片段、点云坐标或视频帧，并完成分类？如果直接对 50,000 个像素做自注意力，$N^2$ 的代价不可接受；另一方面，如果只输出一个池化向量，又难以保留丰富的细粒度信息。论文的答案是引入一个固定大小的 latent 数组作为信息瓶颈。输入被反复“读入”这个 latent 数组，计算主要在 latent 之间进行；这样输入规模只影响交叉注意力的长度，内部自注意力规模由 latent 数量控制，模型因而可以扩展到传统卷积网络才擅长处理的高维输入。

这个问题与多模态融合的联系在于：latent bottleneck 提供了一种把“输入 token 数”和“模型内部交互 token 数”解耦的通用接口。只要把不同模态都变成 token 序列并加上位置与模态编码，同一套读取机制就能处理它们；这为后来 Flamingo 的 Perceiver Resampler 和 BLIP-2 的可学习 query 提供了直接原型。

### 2. 核心贡献

第一，提出不对称注意力的 latent 瓶颈。输入 token 只作为 key 和 value，被少量可学习 latent 通过交叉注意力读取；latent 再通过自注意力相互交流。这样输出长度由 latent 数 $L$ 决定，而不是由输入长度 $N$ 决定，避免了在原始输入上做平方级自注意力。

第二，提出迭代式注意力结构。模型用多个结构相同、可以共享权重的 block 反复执行“latent 读取输入”和“latent 内部交互”。由于每一轮都会重新读取输入，模型可以用有限的 latent 和深度逐步抽取信息；权重共享还显著减少了参数量，使深层迭代更可行。

第三，展示一个尽量通用的感知架构。Perceiver 不依赖 2D 卷积或特定模态的局部网格假设，而是把图像像素、音频 spectrogram、点云、视频帧等统一视为 token，配合位置编码和模态编码，使用同一类模型完成多种分类任务。

第四，在多个模态上验证其竞争力：在 ImageNet 上直接处理 50,000 个像素，不依赖 2D 卷积，仍能达到与 ResNet-50 和 ViT 可比的分类表现；在 AudioSet、点云、视频与视频加音频任务上也取得有竞争力或更好的结果。论文还通过改变 latent 数量、深度和权重共享等设置，分析瓶颈大小、模型容量与计算成本之间的权衡。

### 3. 方法与结构

设输入被编码成 $N$ 个 token 的序列

$$
X\in\mathbb{R}^{N\times d}
$$

每个 token 是由原始信号（像素值、音频片段、点云坐标等）经过线性投影得到的向量，并加上位置编码；多模态输入还会加模态编码，告诉模型这个 token 来自图像、音频还是其他来源。固定大小的 latent 数组为

$$
Z\in\mathbb{R}^{L\times d}
$$

其中 $L$ 远小于原始输入长度 $N$，例如处理 50,000 个像素时 latent 只取数百个。注意力计算采用标准形式：

$$
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V
$$

Perceiver 的一个 block 包含两步关键计算。先用 latent 查询输入 token：

$$
Z\leftarrow Z+\mathrm{Attn}(Z,X,X)
$$

再用 latent 做自注意力：

$$
Z\leftarrow Z+\mathrm{Attn}(Z,Z,Z)
$$

每一步之后都接 LayerNorm、残差连接和前馈网络；多个 block 依次堆叠，且可以在 block 之间共享参数。需要注意，输入 token $X$ 本身不被自注意力更新，也不互相注意；它们始终只是被读取的 key/value。latent 是唯一在层间流动的状态，每个 block 都重新从原始输入中读取信息。

从代价上看，交叉注意力的注意力矩阵形状为 $L\times N$，计算量约为 $\mathcal{O}(NLd)$；latent 自注意力的代价约为 $\mathcal{O}(L^2d)$。与直接在输入上做自注意力的 $\mathcal{O}(N^2d)$ 相比，当 $N\gg L$ 时节省巨大。但输入长度仍然进入计算：$N$ 越大，每一层的交叉注意力越贵，显存中也需要保存 $L\times N$ 的注意力权重或分块处理它。latent 数 $L$ 则控制瓶颈容量和内部交互成本；$L$ 太小会压缩过度，太大又会增加 latent 自注意力和显存开销。

由于没有卷积的局部性先验，位置信息必须显式加入。论文对图像使用位置编码来区分像素坐标，对点云、音频和视频也采用相应的位置表示；如果去掉位置编码，模型原则上对所有输入 token 的排列不变，难以判断空间或时间关系。分类时，最终的 latent 表示被读出为类别 logits；读出头如何设计不是这段机制的重点。整体数据流因此是：先对原始信号加位置与模态编码，再由固定长度 latent 迭代读取，最后读出分类结果，而不是先为每种模态设计一个独立编码器再做融合。

### 4. 数据、训练与实验设置

论文选择的评测覆盖多种典型感知模态。图像分类使用 ImageNet，输入不是经过卷积网络下采样的特征图，而是约 50,000 个原始像素 token；音频使用 AudioSet 的 spectrogram 片段；点云使用 ModelNet40 一类的 3D 点集；视频则在时序帧上做分类，并进一步考察视频与音频同时输入的场景。对每种模态，作者都采用与该领域匹配的预处理、数据增强和位置编码，但核心模型和读取机制尽量保持一致。

训练按各基准的常规协议进行：使用交叉熵分类损失，Adam 系列优化器、学习率调度和正则化随数据集设置。图像入口的关键区别是不使用 2D 卷积，而是把像素或小块直接投影成 token；音频、点云和视频各自也转成 token 序列，并加上相应的位置与模态信息。latent 数组的大小、block 数和是否共享权重是论文重点考察的结构超参数。

对比基线是各模态的强专用模型。图像侧包括 ResNet-50 和 ViT 等；音频、点云和视频侧分别使用该领域常用的专用架构。由于 Perceiver 的目标不是追求某一模态的最优分数，而是验证一个通用架构能否在多种输入形态上达到竞争性表现，论文同时报告不同模态的精度与可扩展性，并关注参数效率和输入规模增大时的行为。可解释性不是本文重点，作者主要通过精度、参数量和可扩展性来支撑“通用感知”的主张。

### 5. 主要结果与证据

最核心的证据来自 ImageNet：Perceiver 直接把 50,000 个像素作为输入，不依赖任何 2D 卷积，在分类精度上达到与 ResNet-50 和 ViT 可比的水平。这说明卷积并不是视觉分类不可或缺的结构先验；如果模型能够通过 latent 反复读取输入并学习位置关系，Transformer 式注意力也可以处理高分辨率视觉输入。不过这里的“可比”是相对当时强基线而言，并不意味着它在该规模下全面超过所有专用模型。

在多模态方面，论文报告 Perceiver 在 AudioSet 上与强音频模型具有竞争力，在点云分类、视频分类以及视频加音频分类等任务上也取得有竞争力或更好的表现。这是“通用感知”主张的关键：同一个 latent 瓶颈架构，只需换输入 token 的构造方式和位置编码，就能在不同模态之间迁移，而不必为每种模态重新设计主干。这一结果也说明，模态特异的局部性假设虽然有助于样本效率，但并非处理高维信号的唯一途径。

消融和扩展实验方面，论文改变 latent 数量、block 数和权重共享方式，考察模型容量与精度的关系。较大的 latent 能保留更多细节、提高精度，但会增加 latent 自注意力和显存；更深的迭代能扩大模型的感受野、让 latent 逐步抽取信息，但也会增加计算量；权重共享则用更少的参数实现较深的结构。论文据此讨论了“瓶颈大小”与“计算效率”的权衡，也提示输入 token 数越多，交叉注意力的成本越高，latent 并不是让一切变成常数的魔法。

另一组证据是输入规模的可扩展性。Perceiver 能够处理数万像素，而普通全自注意力在这一长度上不可行；它把输入侧自注意力的平方代价转移到了 $L\times N$ 的交叉注意力上。这个结果既解释了模型为什么叫“Perceiver”，也说明了它在多模态场景中的吸引力：模态差异可以交给输入编码与位置编码，而模型内部只需要维护一个固定规模的 latent 工作区。

### 6. 局限与影响

Perceiver 的局限首先在瓶颈本身。固定数量的 latent 必须概括整幅图像或整段音频，压缩必然损失细节；当任务依赖小物体、精细空间关系、密集文字或长尾细节时，少量 latent 可能不够，增加 latent 又会推高计算成本。其次，输入长度仍然进入交叉注意力的代价，$L\times N$ 的注意力矩阵在高分辨率或长视频下依然可观；它消除了输入自注意力的 $N^2$，但没有消除读取长输入的成本。第三，模型没有卷积的局部性先验，在数据较少时可能比精心设计的模态专用模型更难训练；输入预处理、位置编码和模态编码仍然带有手工设计，所谓“通用”是架构层面的，不是完全无假设。

此外，论文的实验主要围绕分类和谱图、点云、视频等相对集中的基准，尚未展示如何用同一套 latent 解码出任意结构化的输出，例如检测框、分割掩码或长文本。图像、音频、点云、视频的评测通常是单模态分类，对多模态联合推理和交错输入的训练仍只是架构上的可能性，而不是充分验证的能力。参数量和计算成本的比较也依赖于具体实现，不能简单理解为 Perceiver 在所有预算下都更省。

影响方面，Perceiver 的 latent bottleneck 成为后续工作的重要模板。Perceiver IO 把它扩展到通用输出查询，使模型可以处理任意输出结构；Flamingo 的 Perceiver Resampler 用少量可学习 query 把变长视觉特征压成固定数量的视觉 token，再通过门控交叉注意力插入冻结语言模型；BLIP-2 的 Q-Former 也采用 query 读取冻结视觉编码器的思路。更一般地，它启发了“把长输入压缩成少量 query 表示，再与语言或其他模态交互”的设计语言，影响了视觉语言模型中的连接器、重采样器和多模态融合层。它也在概念上提醒：融合的关键不只是把 token 拼在一起，而是决定哪些信息进入瓶颈、在什么深度被读取，以及输入长度和内部工作区长度如何分配。

### 7. 阅读路线与思考题

建议先看论文的架构示意图，区分输入 token、latent 数组、交叉注意力与 latent 自注意力，确认“只有 latent 在层间更新”；再读方法部分对不对称注意力和迭代计算的描述，写下 $L$ 与 $N$ 分别出现在哪些计算里；然后读 ImageNet、AudioSet、点云和视频实验，理解“通用架构”到底在哪里通用、代价是什么；最后看 latent 数、深度、权重共享等消融，以及作者关于瓶颈和可扩展性的讨论。

可以带着这些问题读：如果直接在 50,000 个像素上做自注意力，计算量和显存为什么不可接受？latent 交叉注意力把代价降到了什么量级，又留下了哪些随 $N$ 增长的开销？为什么 latent 之间还需要自注意力，只有交叉注意力会怎样？位置编码和模态编码分别解决什么问题，去掉会有什么后果？Perceiver 的“通用”与“没有先验”是否被实验结果完全证明？当 latent 数远小于输入 token 数时，瓶颈到底丢掉了什么信息？它和早融合、晚融合、co-attention 相比，交互发生在哪一层、沿着什么路径？这些问题对应本课把 Perceiver 的机制与后续 Resampler、Q-Former 联系起来的线索。

阅读本课材料时，建议先回答课程 README 中提出的融合与瓶颈问题，再把关键公式、数据流和实验对应到 `impl/` 的具体张量形状；论文原文尚未下载时，可先依据本页整理的结构与论文摘要建立框架，网络恢复后再阅读论文正文核对细节。扩展论文、官方代码和更多资料见课程 README 的“扩展论文”和“官方资源”。

## 扩展论文

- [ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations (1908.02265)](https://arxiv.org/abs/1908.02265)
- [LXMERT: Learning Cross-Modality Encoder Representations from Transformers (1908.07490)](https://arxiv.org/abs/1908.07490)
- [UNITER: UNiversal Image-TExt Representation Learning (1906.06755)](https://arxiv.org/abs/1906.06755)
- [Flamingo: a Visual Language Model for Few-Shot Learning (2204.14198)](https://arxiv.org/abs/2204.14198)

## 官方资源

- [Perceiver 项目页](https://deepmind.google/discover/blog/perceiver-a-general-purpose-machine-learning-architecture/)

## 学习仓库与补充资料

- [lucidrains/perceiver-pytorch](https://github.com/lucidrains/perceiver-pytorch)
- [OpenFlamingo（视觉交叉注意力）](https://github.com/mlfoundations/open_flamingo)
- [ViLBERT 官方仓库](https://github.com/facebookresearch/vilbert-multi-task)

## 读完要能回答

1. 早融合、晚融合、co-attention、cross-attention 在计算量和信息交互上的取舍是什么？
2. Perceiver 的 latent array 为什么能处理任意模态和任意输入长度？
3. cross-attention 中 query 数量远小于 key/value 数量时，瓶颈在哪里？
4. Flamingo 的 Perceiver Resampler 和 gated cross-attention 为什么可以冻结 LLM？
5. 多模态融合中的 modal dropout / aligned modality dropout 解决什么问题？

## 机制实验（本地可跑）

实现一个 Perceiver IO 最小块：输入两种模态序列（如图像 patch 和文本 token），用可学习 latent queries 做 cross-attention 再 self-attention，比较 latent 数量对参数量、感受野和输出质量的影响。在合成多模态分类任务上对比 concat early fusion、late fusion 与 latent bottleneck。

## 真实任务（作品集）

加载 OpenFlamingo 或 BLIP-2，定位它们的 visual resampler/cross-attention，记录视觉 token 数、latent 数和显存；冻结 LLM 只改 resampler 输出长度，观察指标和延迟。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：12 · SigLIP](../12-siglip/README.md) · [下一站：14 · BLIP →](../14-blip/README.md)
