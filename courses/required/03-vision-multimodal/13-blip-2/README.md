# 13 · BLIP-2

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models**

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

BLIP-2 用 Q-Former 把冻结的视觉编码器接到冻结的 LLM，是理解“视觉 token 如何进入语言模型”的关键过渡。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

BLIP 这类模型要端到端训练视觉编码器、文本编码器和生成模块，成本很高。但当 CLIP、ViT、LLM 等大模型已经存在时，一个自然的想法是：能不能复用它们，只训练一个轻量的“桥接器”，把视觉信息翻译成大语言模型能读懂的表示？

BLIP-2 的答案是 Q-Former。它用一组可学习的 query token 去读取冻结的图像编码器，把变长的视觉特征压成固定数量的查询表示；再通过一个线性投影把这些表示接到冻结的 LLM 上。训练分两个阶段：第一阶段让 Q-Former 学会从图像提取对语言有用的信息（联合 ITC、ITM、ITG 三个目标），第二阶段把 Q-Former 接到 LLM，训练它生成文本。这样视觉编码器和 LLM 都不需要更新，训练成本大幅下降。

本课要回答：为什么冻结这两个大模块仍然有效；Q-Former 里的 query 如何与视觉特征交互；两阶段分别训练什么；它与 LLaVA 的连接方式有什么不同；视觉 token 数量又怎样影响显存与速度。

## 2. 前置知识

- 交叉注意力：query 读 key/value。若 $Q\in\mathbb{R}^{L\times d}$、$K,V\in\mathbb{R}^{N\times d}$，注意力矩阵是 $L\times N$。
- Transformer 编码器块：自注意力、交叉注意力、前馈网络加残差与 LayerNorm。
- 预训练模型复用：冻结（不更新参数）与微调（更新参数）的区别。
- 对比学习、图文匹配、条件生成三个任务的输入输出形式。
- 视觉 token：ViT 把图像切 patch 后得到的序列，长度与分辨率和 patch 大小有关。
- 下游接口：LLM 的输入是一次性嵌入序列，视觉特征需要变成同样维度的 token 才能拼进 prompt。

## 3. 核心概念与公式

BLIP-2 的 Q-Former 可以写成两组 query 的迭代更新。设可学习 query 为 $Q\in\mathbb{R}^{L\times d}$，视觉 token 为 $X\in\mathbb{R}^{N\times d}$，每个 block 做：

$$
Q \leftarrow Q + \mathrm{Attn}(Q,Q,Q)
$$
$$
Q \leftarrow Q + \mathrm{Attn}(Q,X,X)
$$
$$
Q \leftarrow Q + \mathrm{MLP}(Q)
$$

第一步是 query 之间的自注意力，让不同 query 分工；第二步是 query 对视觉 token 的交叉注意力，真正从图像取信息。两层叠加并做 $b$ 个 block 后，输出形状固定为 $L\times d$，与输入长度 $N$ 无关。注意每层交叉注意力的计算还是 $\mathcal{O}(LNd)$：$N$ 越大越贵，但输出的 token 数始终是 $L$，这恰好控制了下游 LLM 的输入长度。

论文中 Q-Former 还共享 query 与文本的注意力，配合三个目标训练：
- ITC：query 表示与文本表示做对比学习（通过文本侧编码器对齐），多负样本、全局对齐。
- ITM：query 与文本做匹配二分类，需要跨模态细粒度判断。
- ITG：给定 query 作为条件，逐 token 生成文本（语言建模）。

第二阶段再把 Q-Former 的输出 $Q$ 通过线性层投影到 LLM 的嵌入维度，与文本 token 一起送入 LLM，只更新 Q-Former 和线性层，训练目标仍是语言建模的交叉熵。LLM 被当作固定解码器，提供语言能力与常识；Q-Former 学的是“如何把图像信息编码成 LLM 容易消费的 token”。

为什么可以冻结？视觉编码器已在图像上预训练，LLM 已在语言上预训练，二者的表征足够强；他们所缺的是“接口”。Q-Former 通过对比、匹配、生成任务学会提取与语言相关的视觉特征，线性层负责维度对齐，而无需改变大模型本身。冻结也减少了显存和灾难性遗忘的风险。

## 4. 模型结构 / 算法流程与数据流

本课 `impl/core.py` 的玩具版本：

```text
图像 (B,3,32,32)
  → ImageEncoder → (B,64,64)     64 个视觉 token
  → QFormer：可学习 query (1,4,64) → expand 成 (B,4,64)
      QFormerBlock ×2：query 自注意力 → query 读图像 → FFN
  → (B,4,64)
  → mean over queries → (B,64)
  → Linear → (B,10) 分类 logits
```

`ImageEncoder` 用卷积得到 8×8 的空间网格；`QFormerBlock` 的 `forward` 里 `self_attn(q,q,q)` 先让 query 互相交流，然后 `cross_attn(q, image_tokens, image_tokens)` 让 query 读取图像，最后接 FFN；`QFormer` 保存形状 `(1,Q,D)` 的 query 参数并逐层更新，输出前做 LayerNorm；`MiniBLIP2` 对 query 输出取平均后分类。

和真实 BLIP-2 的差别：论文用 32 个 query，本课用 4 个；论文冻结视觉编码器与 LLM，本课为在 CIFAR 上从零训练而全部更新；论文的 Q-Former 接入 LLM，本课用分类头代替。这些简化保留了核心机制，但不能用来评价 BLIP-2 的真实生成能力。

## 5. 训练目标与推理流程

BLIP-2 的两阶段训练可以概括为：

1. **第一阶段（表示学习）**：冻结视觉编码器，训练 Q-Former，目标为 ITC、ITM、ITG。输入的视觉特征来自冻结编码器，文本来自图文数据；这一阶段让 query 学会提取对语言有意义的信息。
2. **第二阶段（生成学习）**：冻结视觉编码器与 LLM，训练 Q-Former 和线性投影。Q-Former 输出作为视觉前缀与文本一起送入 LLM，LLM 做自回归生成，损失是逐 token 交叉熵。此阶段把 query 表示对齐到 LLM 的输入空间。

本课只跑了第一阶段的简化任务（分类），没有第二阶段。实测：`MiniBLIP2(d_model=64, n_heads=4, num_queries=4, num_layers=2)`，158,026 参数；AdamW，lr=2e-3，batch=64，15 个 epoch；测试准确率 0.4160。训练 loss 降到 0.9020 而测试 loss 升到 1.8512，出现明显过拟合，原因是只有 2048 张训练图、视觉编码器从头训练且 Q-Former 与之一同更新。

推理时，真实 BLIP-2 先让 Q-Former 生成固定长度的 query 表示，投影后作为 LLM 的前缀，再由 LLM 回答或描述。本课则把 query 平均后接分类头。理解这一接口是阅读后续 LLaVA 的基础：LLaVA 用投影层直接保留所有视觉 patch，BLIP-2 则先用 query 压缩。

## 6. 关键设计取舍与常见误区

第一，Q-Former 的输出长度与图像分辨率解耦。输入 token 再多，输出只由 query 数 $L$ 决定；这有利于控制 LLM 上下文长度。但压缩必然丢失细节：当任务需要读密集小字或精细空间关系时，固定少量 query 可能不够。这是 BLIP-2 与 LLaVA 路线的重要取舍。

第二，query 之间必须有自注意力。只保留交叉注意力的话，每个 query 独立读图像，容易提取重复信息、缺乏分工；自注意力让它们协调，各自负责不同的视觉内容。但 query 数也不能无限增大，否则既增加成本，又可能让部分 query 闲置。

第三，冻结不是一个“免费”的选择。它省计算、便于复用，但也意味着视觉编码器和 LLM 的偏差无法修正；如果下游任务与预训练分布差得远，仅靠 Q-Former 可能无法弥补。BLIP-2 的设计前提是视觉编码器和 LLM 已经足够强。

第四，两阶段目标不同，不要混为一谈。第一阶段是“抽取”，第二阶段是“接入生成”。只做第一阶段，得到的是一个好的视觉摘要器；只做第二阶段，可能学不到细粒度对齐。论文通过消融讨论了两阶段各自的作用。

第五，和 LLaVA 的区别：BLIP-2 是“压缩再接入”，用 Q-Former 把视觉压到固定 query 数并保留与语言相关的信息，LLM 冻结；LLaVA 是“投影后拼接”，用 MLP 把视觉 patch 直接映射到 LLM 维度作为前缀，连接器简单、保留更多视觉 token，且进行端到端视觉指令微调。

## 7. 与本课机制实验的对应

`impl/core.py` 中：`ImageEncoder` 输出 `(B,64,64)`；`QFormerBlock` 包含 `self_attn` 与 `cross_attn` 两个 `nn.MultiheadAttention`，并各自带 LayerNorm 与残差；`QFormer` 用 `nn.Parameter` 存储 query 表，`expand(B,-1,-1)` 复制到每个样本后逐层交互；`MiniBLIP2` 对 `(B,4,64)` 求均值得到 `(B,64)`，再经 `head` 输出 `(B,10)`。

实验数据流在 `results.md` 中验证了：图像 token 形状 `(B,64,64)`、query 形状 `(B,4,64)`、输出 `(B,4,64)`、分类 `(B,10)`，以及 query 自注意力和交叉注意力都能正常反传。课程要求记录视觉 query 数量与输入 LLM 的 token 数；本课的 query 数就是 4，若迁到真实模型，对应论文的 32 个 query 和固定的 LLM 前缀长度。值得做的对照：改 `num_queries` 为 1/2/4/8，或去掉 query 自注意力，观察准确率与过拟合是否变化；再记录参数量与 token 数的变化。

## 8. 自测与论文阅读提示

用课程问题自测：为什么可以冻结图像编码器和 LLM、只训练 Q-Former；learnable queries 如何与视觉特征交互；两阶段分别训练什么；BLIP-2 与 LLaVA 的连接方式有什么不同；视觉 token 数量如何影响显存和推理速度。再思考：query 自注意力缺失会怎样？图像 token 增加时 Q-Former 计算量如何变化？均值池化与取第一个 query 做分类有何区别？

读论文时先看 Q-Former 结构图，把 query 的两种注意力与两个阶段对应起来；再看第一阶段的三个目标和第二阶段的损失；最后读消融，尤其是冻结/解冻、query 数、两阶段贡献。论文里关于零样本和生成能力的实验结果需要回到原文核对，本课只强调结构与机制。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models
- 作者：Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi
- 发表：ICML 2023（2023）
- arXiv：<https://arxiv.org/abs/2301.12597>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

视觉语言预训练通常需要端到端训练视觉编码器、文本编码器和生成模块。当模型规模达到数十亿参数时，这条路线意味着要同时更新视觉塔和语言塔，训练成本、显存需求和工程复杂度都极高；更麻烦的是，每种新的视觉编码器或语言模型都要重新配套训练。另一方面，社区已经拥有强大的预训练图像编码器（如 CLIP、EVA-CLIP 的 ViT）和强大的大语言模型（如 OPT、Flan-T5）。这些模型各自在自己的模态上学到了很好的表示，但它们之间没有接口：图像编码器输出的是视觉 token，LLM 需要的是词嵌入空间中的 token，二者的维度、语义和输入长度都不匹配。

BLIP-2 的问题是：能否不更新图像编码器和 LLM，只训练一个轻量的“桥接器”，把冻结视觉编码器的输出翻译成冻结 LLM 能消费的视觉 token，并分阶段学习表示与生成？这一设定的好处在于，视觉塔和语言塔可以按需替换，训练只发生在一个小模块上；但难点也很直接：如果桥接器太弱，视觉细节会丢失；如果视觉编码器和 LLM 都不适应对方，桥接器需要用少量参数弥补两个巨大预训练模型之间的鸿沟。论文给出的桥接器是 Q-Former，它用一组可学习 query 读取视觉特征，再与文本交互，最后把查询表示接入 LLM。

### 2. 核心贡献

第一，提出 Querying Transformer（Q-Former）。它维护 32 个可学习 query，每个 768 维，通过交叉注意力从冻结图像编码器读取视觉 token，并通过共享的自注意力层让 query 之间以及 query 与文本 token 交互。这样，输出的视觉表示长度固定为 32 个 token，而不是随图像分辨率和 patch 数增长。

第二，提出两阶段预训练。第一阶段只冻结图像编码器，训练 Q-Former，同时优化图像-文本对比（ITC）、图像-文本匹配（ITM）、图像条件文本生成（ITG）三个目标，让 query 学会提取对语言有用的视觉信息；第二阶段冻结图像编码器和 LLM，只训练 Q-Former 与线性投影，用语言建模损失把视觉查询表示接入 LLM 的生成过程。

第三，在很低的训练参数预算下取得强结果。论文报告 BLIP-2 在零样本 VQAv2 上比 Flamingo-80B 高 8.7%，而可训练参数少 54 倍；在多项视觉语言任务上取得当时的最好表现，并展示了“根据自然语言指令进行零样本图像到文本生成”的涌现能力。

第四，展示了冻结大模型、只训练连接器的预训练范式。BLIP-2 把“利用现成视觉编码器”和“利用现成 LLM”统一到一个框架里，模型规模和可替换性都因此提高；Q-Former 也成为后续指令微调（如 InstructBLIP）和多模态大模型的重要组件。

### 3. 方法与结构

设冻结图像编码器输出

$$
X\in\mathbb{R}^{N\times d_v}
$$

其中 $N$ 是视觉 token 数，由图像分辨率和 patch 大小决定；$d_v$ 是视觉特征维度。Q-Former 维护可学习 query

$$
Q\in\mathbb{R}^{L\times d},\qquad L=32,\ d=768
$$

它的核心是一个可堆叠的 Transformer block。query 先在自身之间做自注意力，使不同 query 分工：

$$
Q\leftarrow Q+\mathrm{Attn}(Q,Q,Q)
$$

然后通过交叉注意力从视觉 token 读取信息：

$$
Q\leftarrow Q+\mathrm{Attn}(Q,X,X)
$$

随后接前馈网络与残差。与 Perceiver 类似，$X$ 本身不被更新，只作为 key 和 value；不同之处在于 Q-Former 还要与文本 token 交互。论文中 Q-Former 包含共享自注意力层的图像 Transformer 与文本 Transformer：query token 与文本 token 拼接在一起做自注意力，因此 query 不但彼此交流，也能根据任务读取文本信息；文本则通过共享注意力看到 query 已经提取的视觉内容。Q-Former 的权重从 BERT-base 初始化，交叉注意力层随机初始化。

第一阶段有三个目标。ITC 让查询侧的图像表示与文本侧表示在批次内做对比学习，使两者在全局嵌入空间对齐；具体来说，图像侧查询表示和文本 $[\mathrm{CLS}]$ 表示经过投影后计算相似度，使用 in-batch 负样本做 InfoNCE。ITM 把 query 与文本一起过共享自注意力，再用文本 $[\mathrm{CLS}]$ 的输出接二分类头，判断该文本与图像是否匹配；这一步需要对每个候选文本都走一次跨模态交互。ITG 把文本侧切换到因果解码模式，让 query 作为视觉条件，自回归生成对应描述；生成时文本只能看到前面的词，query 则通过共享注意力向文本提供视觉信息。

第二阶段把 Q-Former 的输出接到 LLM。第一阶段的 query 表示经过一个线性层投影到 LLM 的嵌入维度，得到 32 个视觉 token；它们与文本嵌入拼接，作为 LLM 的输入前缀。LLM（OPT 为解码器式，Flan-T5 为编码器-解码器式）保持冻结，Q-Former 和线性投影继续训练，损失是文本的下一 token 交叉熵：

$$
\mathcal{L}_{\text{gen}}
=-\sum_{t}\log p_\theta(w_t\mid w_{<t}, V)
$$

其中 $V$ 是 Q-Former 输出的视觉 token。由于 LLM 不更新，它原有的语言能力、常识和指令跟随倾向被保留；Q-Former 学的是“怎样把图像信息编码成 LLM 容易消费的 token”，线性层只负责维度对齐。整个流程中，图像编码器和 LLM 都是现成模型，训练只发生在 Q-Former 与投影层上。

### 4. 数据、训练与实验设置

论文沿用大规模网页图文对，规模约为 1.29 亿张图像量级，与 BLIP 的数据来源和量级相近。图像编码器选用冻结的 CLIP ViT-L/14，并在更强设置下使用 EVA-CLIP 的 ViT-g/14；LLM 既有解码器式的 OPT（2.7B、6.7B、13B 等规模），也有编码器-解码器式的 Flan-T5（Base、Large、XL、XXL 等规模）。这些组合让论文能够比较不同语言模型规模和结构对生成质量的影响。

第一阶段在冻结图像编码器上训练 Q-Former。输入是图像-文本对，图像先经冻结视觉塔得到 $X$，Q-Former 在 ITC、ITM、ITG 三个目标下学习；由于视觉塔不更新，视觉 token 可预先缓存，训练开销集中在 Q-Former 和文本侧。第二阶段冻结图像编码器与 LLM，训练 Q-Former 和投影层；输入是图像与对应文本，Q-Former 输出视觉前缀，LLM 以语言建模损失学习续写。这个阶段把第一阶段的“视觉-语言表示”转换为“视觉到语言的生成”。

评测覆盖零样本和微调设置。零样本任务包括 VQAv2、GQA、OK-VQA、A-OKVQA 等视觉问答，NoCaps 与 COCO 图像描述，以及 Flickr30K、COCO 图文检索；此外还定性展示根据自然语言指令描述图像的零样本图像到文本生成。对比对象包括当时最强的端到端视觉语言模型、BLIP 系列基线以及 Flamingo-80B。论文也报告不同图像编码器、不同 LLM、不同可训练参数规模下的结果，以说明性能增益来自连接器与冻结大模型的组合，而不是单一指标上的偶然。

### 5. 主要结果与证据

最醒目的数字是零样本 VQAv2：BLIP-2 比 Flamingo-80B 高 8.7%，而可训练参数少 54 倍。这个对比针对的是参数效率：Flamingo-80B 需要训练门控交叉注意力等大量新增参数，BLIP-2 只训练 Q-Former 和线性投影（Q-Former 约 1.88 亿参数），却能借助冻结图像编码器和冻结 LLM 的既有能力在同一个零样本任务上取得更高分数。这里必须注意比较口径：论文比较的是可训练参数量，而不是推理总参数量；BLIP-2 仍需运行视觉塔和 LLM，只是不更新它们。

在覆盖多种任务的评测中，论文报告 BLIP-2 在视觉问答、图像描述和图文检索上达到当时的最优或极具竞争力的结果，尤其在参数量远小于对比模型的情况下表现突出。它还展示了零样本图像到文本的生成能力：给定一张图和自然语言指令，模型能够写出与画面相符的描述，而不需要针对该任务微调。这里的“涌现”指的是在大规模预训练和 LLM 接入之后自发出现的行为，论文用定性样例和基准结果来支持，而不是声称模型已经具备通用指令理解。

消融实验围绕几个设计点展开。首先比较 Q-Former 与简单线性投影：二者都接冻结视觉塔和 LLM，但 Q-Former 通过 query 与文本的交互、视觉交叉注意力和三目标训练，能在固定输出长度下更有效地抽取与语言相关的信息。其次比较查询数量与是否加载第一阶段权重：更多 query 提供更大的表示容量，加载第一阶段预训练权重让第二阶段从已经对齐的表示出发而不是随机初始化。再次考察冻结与更新视觉编码器或 LLM 的差异：更新大模型能带来更强适配，但会大幅增加可训练参数和训练成本；冻结策略在这项工作的效率目标下仍能给出强结果。论文还比较不同规模的 OPT 与 Flan-T5，说明语言模型能力越强，同一视觉查询表示能支持越好的生成。

这些结果共同说明：Q-Former 承担的是“压缩和选择”的职责。它把可变长度的视觉特征压成 32 个查询 token，减少了 LLM 的上下文长度，并在第一阶段通过对比、匹配、生成三目标保留了语言相关的内容。它与 Flamingo 的 Perceiver Resampler 有相似的结构直觉，但 BLIP-2 进一步把查询器与 LLM 的两阶段训练结合起来。其成功也解释了后续路线分化：一条是继续优化 Q-Former（如 InstructBLIP），另一条是像 LLaVA 那样用更简单的投影层保留更多视觉 token。

### 6. 局限与影响

BLIP-2 的局限首先来自固定查询数的压缩。32 个 token 对自然图像描述和常见问答通常够用，但对密集文字、精细空间关系、小物体识别、图表或长文档图像，压缩可能丢信息；增加 query 会提高表示能力，也会增加 LLM 的输入长度和计算量。其次，视觉编码器和 LLM 都被冻结，这既是效率来源，也是能力上限：如果预训练图像塔对某个领域不适应，或者 LLM 缺少相关语言知识，Q-Former 只能重新组织已有表示，难以根本修正两个大模型的偏差。冻结还意味着两阶段中 Q-Former 必须在“对视觉塔有意义的表示”和“LLM 能消费的表示”之间同时妥协，训练目标之间的权衡需要调参。

生成能力方面，接入 LLM 带来的流畅文本并不等于可靠的视觉 grounding。Q-Former 生成的是紧凑视觉摘要，LLM 仍可能根据语言先验补全图像中没有的对象，产生幻觉；“根据指令进行零样本图像到文本生成”是论文展示的涌现行为，但其覆盖范围、指令复杂度和鲁棒性有限，不能直接等同于通用对话或多步推理。两阶段预训练也意味着流程较长：第一阶段要训练 Q-Former 的对比、匹配和生成目标，第二阶段再适配 LLM；数据噪声和第一阶段的匹配误差会传递到后面的生成。

影响方面，BLIP-2 把“冻结视觉编码器 + 冻结 LLM + 轻量桥接器”确立为视觉语言预训练的重要范式。它启发了 InstructBLIP 在 Q-Former 上做指令微调，也影响了 MiniGPT-4 等模型用查询式连接器接入 LLM；同时，LLaVA 等后续工作选择了更简单的线性或 MLP 投影并保留更多视觉 token，可以看作对 BLIP-2 压缩取舍的另一种回答。Q-Former 的“可学习 query 读取视觉特征”也延续了 Perceiver 的 latent bottleneck 思路，成为连接感知模型与语言模型的常见接口。BLIP-2 的核心遗产不只是某个分数，而是证明了：不必端到端重训所有大模型，精心设计的连接器和分阶段目标也能把现成模型组合成强大的多模态系统。

### 7. 阅读路线与思考题

阅读时先看总架构图，把冻结图像编码器、Q-Former、冻结 LLM 三部分分开，确认哪些参数参与第一阶段、哪些参与第二阶段；再读 Q-Former 的结构，特别关注 query 自注意力、query 对视觉特征的交叉注意力，以及 query 与文本共享自注意力的作用；随后看 ITC、ITM、ITG 三个目标各自的输入和输出形式；最后读第二阶段如何把 32 个查询 token 变成 LLM 的视觉前缀，以及消融中 Q-Former、查询数和两阶段的作用。

可以带着这些问题读：为什么 Q-Former 的输出长度与图像分辨率无关，这对 LLM 上下文和显存意味着什么？如果只用线性投影把视觉 token 接到 LLM，会失去什么，LLaVA 为什么反而选择简单投影？Q-Former 为什么需要 query 之间的自注意力，去掉会怎样？ITC、ITM、ITG 三个目标分别让 query 学到什么，为什么先做表示学习再做生成学习？冻结 LLM 的好处和代价分别是什么？可训练参数少 54 倍与推理成本低是同一件事吗？BLIP-2 的 32 个视觉 token 在什么任务上可能成为瓶颈，如何验证？把这些问题与 Perceiver 的 latent bottleneck、Flamingo 的 Perceiver Resampler、LLaVA 的视觉前缀方案对照，就能看清“固定数量查询压缩”与“保留全部视觉 token”两条路线各自的取舍。

## 官方资源

- [官方项目（LAVIS / BLIP-2）](https://github.com/salesforce/LAVIS/tree/main/projects/blip2)
- [技术文档（Hugging Face BLIP-2）](https://huggingface.co/docs/transformers/model_doc/blip-2)
- [官方模型卡](https://huggingface.co/Salesforce/blip2-opt-2.7b)

## 学习仓库与补充资料

- [LAVIS 的训练/推理示例](https://github.com/salesforce/LAVIS)
- [LAVIS / BLIP-2 项目说明](https://github.com/salesforce/LAVIS/tree/main/projects/blip2)

## 读完要能回答

1. 为什么可以冻结图像编码器和 LLM，只训练 Q-Former？
2. Q-Former 中的 learnable queries 是如何与视觉特征交互的？
3. BLIP-2 的两阶段预训练分别训练什么？
4. BLIP-2 与 LLaVA 的视觉-语言连接方式有什么不同？
5. 视觉 token 数量如何影响显存和推理速度？

## 机制实验（本地可跑）

跑 BLIP-2 推理，记录视觉 query 数量和输入 LLM 的 token 数量；用 50-100 条样本比较 BLIP-2 与 CLIP 在 caption、VQA、检索任务上的适用边界。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：12 · BLIP](../12-blip/README.md) · [下一站：14 · Flamingo →](../14-flamingo/README.md)
