# 11 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**Perceiver: General Perception with Iterative Attention**

> **提示**：本课既服务 Flamingo/BLIP-2，也为后面 Q-Former、Perceiver Resampler 和长视频 token 压缩打基础。

## 先修

09 · CLIP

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

## 原始论文

- **标题**：Perceiver: General Perception with Iterative Attention
- **作者**：Andrew Jaegle, Felix Gimeno, Andrew Brock, Andrew Zisserman, Oriol Vinyals, João Carreira
- **发表**：ICML 2021（2021）
- **arXiv**：[abs/2103.03206](https://arxiv.org/abs/2103.03206)
- **PDF**：[arxiv.org/pdf/2103.03206](https://arxiv.org/pdf/2103.03206)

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

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：10 · SigLIP](../10-siglip/README.md) · [下一站：12 · BLIP →](../12-blip/README.md)
