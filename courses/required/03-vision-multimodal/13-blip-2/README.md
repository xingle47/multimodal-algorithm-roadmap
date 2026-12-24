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
- [论文原文与阅读提示](paper/README.md)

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

## 原始论文

- **标题**：BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models
- **作者**：Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi
- **发表**：ICML 2023（2023）
- **arXiv**：[abs/2301.12597](https://arxiv.org/abs/2301.12597)
- **PDF**：[arxiv.org/pdf/2301.12597](https://arxiv.org/pdf/2301.12597)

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

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：12 · BLIP](../12-blip/README.md) · [下一站：14 · Flamingo →](../14-flamingo/README.md)
