# 18 · What Matters When Building VLMs

> M2 · VLM 架构与训练　｜　必修　｜　主论文：**What matters when building vision-language models?**

> **提示**：这篇论文没有独立 GitHub 仓库，官方实现和权重通过 Hugging Face Transformers / Idefics2 发布。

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

这是 Idefics2 的“配方论文”：系统讨论冻结/解冻、视觉-语言融合方式、分辨率、数据配比和训练策略，答案对工程决策非常实用。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Idefics2 的论文是一篇“配方论文”：它不只提出一个新模块，而是系统讨论视觉编码器、视觉-语言融合方式、分辨率、数据配比和训练策略中哪些选择真正重要。对本课来说，核心问题是：图像和文本应该怎样交互？一种做法是 cross-attention，让文本 token 当 query 去读取图像 token；另一种做法是 token-concatenation，把图像和文本 token 拼成一条序列一起做 self-attention，这也是全自回归 VLM 的形态。本课用同一套小型编码器和 CIFAR 数据实现这两种融合，并比较视觉编码器冻结与解冻，观察参数量、可训练参数和准确率的变化。学完要能回答：Idefics2 在视觉编码器、连接器、语言模型上做了哪些选择；为什么“全自回归 + LoRA”可能优于复杂的交叉注意力结构；视觉 token 数与 OCR/文档能力是什么关系；数据质量和配比为何可能比单纯扩大模型更重要；论文的哪些结论迁移到自己的项目时要重新验证。

## 2. 前置知识

先要掌握自注意力与交叉注意力的区别。自注意力中 $Q$、$K$、$V$ 来自同一序列；交叉注意力中 $Q$ 来自一个序列、$K$ 和 $V$ 来自另一个序列，因此形状和 mask 都要分开检查。还要理解多头注意力的拆头与合并、LayerNorm、残差连接、FFN，以及“token 序列 + padding mask”的批处理方式。需要知道模型参数与可训练参数的区别：冻结某个模块就是把它的 `requires_grad` 设为 False，前向仍然参与，但反向不更新。LoRA（低秩适配）本课没有实现，但读论文时会遇到：它冻结原权重，只训练低秩增量。17 课的设计空间思路在这里会继续用到：每次只改变一个设计维度。

## 3. 核心概念与公式

设图像经 patch 编码得到 64 个视觉 token：$I_{\text{tok}}\in\mathbb{R}^{B\times64\times d}$；文本 token 经嵌入和位置编码得到 $T\in\mathbb{R}^{B\times L\times d}$，其中 $d=64$。交叉注意力的定义是

$$
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

在 cross 路径里 $Q=W_Q\cdot\mathrm{LayerNorm}(T)$，$K=V=W_{\text{KV}}\cdot\mathrm{LayerNorm}(I_{\text{tok}})$，所以注意力分数形状是 $(B,L,64)$，输出形状是 $(B,L,d)$。它只让文本读取图像，图像 token 本身不读取文本。融合后用残差连接：$T\leftarrow T+\mathrm{Attn}(\cdots)$，再做 LayerNorm 和 FFN，同样加残差。最后只对文本有效位置做 masked mean，得到一个 $(B,d)$ 句向量，送入分类头。

token-concatenation 则把两条序列拼起来：$X=[I_{\text{tok}};T]\in\mathbb{R}^{B\times(64+L)\times d}$，做一次 self-attention；mask 里图像 token 恒为有效，文本按 `attention_mask` 屏蔽补齐位。这样图像和文本可以双向互相看。两种融合都需要位置或模态信息来区分 token 来自哪里，本课文本有自己的位置嵌入，concat 时靠位置与 mask 区分；真实模型通常还需要图像边界 token 或模态类型嵌入。

论文提到的 LoRA 可写成：对冻结权重 $W\in\mathbb{R}^{d\times k}$，增加低秩增量 $W'=W+(\alpha/r)BA$，其中 $B\in\mathbb{R}^{d\times r}$、$A\in\mathbb{R}^{r\times k}$，$r\ll\min(d,k)$，只训练 $B$、$A$。这样可训练参数远少于全量微调。论文的“全自回归 + LoRA”方案把图像 token 和文本 token 放在同一个 decoder 序列里预测下一个 token，而不是额外加交叉注意力模块。

## 4. 模型结构 / 算法流程与数据流

`MiniIdefics2` 的 `PatchEmbed` 是 `Conv2d(3,64,kernel_size=4,stride=4)`，输入 $(B,3,32,32)$ 输出 $(B,64,64)$；文本用字符 `Embedding` 加可学习 `text_pos`，形状 $(B,L,64)$。两条路径共用同一个视觉 patch 编码器，只在融合处分支。cross 路径：文本先过 `cross_norm_q` 得到 $Q$，图像过 `cross_norm_kv` 得到 $K$、$V$，调用 `nn.MultiheadAttention`（$Q$ 长度 $L$、$K/V$ 长度 64），残差加回文本，再过 `cross_out_norm` 和 FFN 得到 $(B,L,64)$，最后对文本 mask 做加权平均。concat 路径：把 `image_tokens` 和 `text_tokens` 沿序列维拼成 $(B,64+L,64)$，构造 padding mask，经过一层 `TransformerEncoderLayer`，取出序列的后 $L$ 个位置作为文本部分，同样 masked mean。两种路径最后都经过 `norm` 和 `Linear(64,10)` 输出 10 类。run.py 枚举 $\text{fusion}\in\{\text{cross},\text{concat}\}$ 与 $\text{freeze\_vision}\in\{\text{True},\text{False}\}$ 共 4 种配置；冻结时把视觉 patch 参数的 `requires_grad` 关闭，因此可训练参数下降，但模型总参数不变。

## 5. 训练目标与推理流程

任务与 17 课相同：字符级 prompt 的 CIFAR-10 分类，损失是交叉熵。数据 2048 训练/512 测试，每种配置训练 8 个 epoch，batch=64，AdamW，学习率 2e-3。推理时前向得到 10 维 logits，取 argmax。结果（results.md）显示：cross + 冻结视觉 test_acc=0.3203；cross + 解冻 0.2949；concat + 冻结 0.3066；concat + 解冻 0.3027。总参数分别为 40,394 与 40,266，冻结后的可训练参数为 37,258 与 37,130。可以看到：(1) 在本小模型和固定 8 epoch 预算下，cross-attention 略好于 concat；(2) 两种融合都从冻结视觉编码器中受益。这与 Idefics2 论文中“全自回归 + LoRA 可能优于交叉注意力”的方向不完全一致，原因要如实说明：本课没有 LoRA，视觉编码器是从零训练的而非预训练 ViT，数据只有 2048 张，模型和 token 数都很小。因此论文结论不能直接迁移到任意规模，必须重新验证。

## 6. 关键设计取舍与常见误区

第一，cross-attention 的计算量和参数通常更省，因为只有文本侧做 query、图像侧作为 $K/V$；但图像不能直接读取文本，交互是单向的。concat 的 self-attention 计算在长度 $64+L$ 上做，代价更高，却提供双向交互，并天然适合自回归生成和指令数据。第二，concat 需要清楚地区分模态与位置，否则模型可能把图像 token 和文本 token 混为一谈；常见的工程做法是分配不同位置区间或加模态嵌入。第三，冻结视觉编码器的意义取决于它有没有预训练：若视觉塔是从零训练的，冻结更接近一种正则化，可能在小数据上减少过拟合，但也可能限制适配；若视觉塔是预训练 ViT，冻结能保留视觉先验、降低显存与训练成本。第四，解冻并不保证更好：数据越少、训练越短，解冻越容易过拟合；数据越大、训练越充分，解冻才更可能带来收益。第五，论文强调数据质量和配比很重要，不能只盯着模型结构；但本课使用合成/小样本性任务，无法验证这一点。第六，lora 是一种参数高效微调，不是“免费涨点”：学习率、秩和训练数据都会影响结果。第七，用分类准确率代替真实 VLM 指标会掩盖生成、幻觉、格式等问题。

## 7. 与本课机制实验的对应

`impl/core.py` 中，`PatchEmbed` 给出两种融合共享的视觉 token，`MiniIdefics2` 的 `fusion` 参数决定走 cross 还是 concat 分支；`forward` 里同时实现了交叉注意力、残差、FFN、文本 masked mean 和 concat 的 self-attention。`impl/run.py` 遍历 2×2 网格的 fusion 与 freeze_vision 配置，并在日志中报告总参数、可训练参数与 test_acc；`impl/results.md` 给出四项实际输出。最值得讨论的失败/反例是 cross + 解冻视觉：test_acc 只有 0.2949，比同融合冻结低，也比 concat 冻结低；这说明“更多可训练参数”不等于“更好”，在小数据上反而可能难优化。另一个对照是 concat + 解冻 0.3027，也低于 concat 冻结 0.3066。它们正好呼应 README 的自测问题：融合方式与冻结策略都不是无条件最优，结论依赖数据规模和初始化方式。若要扩展，可按论文建议加入 LoRA、使用预训练视觉编码器、增大数据量，再比较结论是否反转。

## 8. 自测与论文阅读提示

合上讲义回答 README 的五个问题，并手画两条数据流：一条是 cross 路径的 $(B,L,64)$ query 对 $(B,64,64)$ 的 $K/V$；另一条是 concat 的 $(B,64+L,64)$ self-attention。然后读 What matters when building vision-language models?（arXiv:2405.02246），重点看它如何从冻结/解冻、融合结构、分辨率、数据配比四类实验归纳“配方”，而不是只记结论。可以对照 Hugging Face Idefics2 的文档与权重页，理解它在工程上如何配置视觉编码器与语言模型。建议自测时能解释：$Q/K/V$ 分别来自哪里；为什么 concat 需要模态或位置信息；冻结在预训练与从零训练模型上的不同含义；为什么“全自回归 + LoRA 更好”需要大规模数据与足够算力才能复现；本课为什么不能得出这个结论。最后把论文中的结论与适用规模、数据条件一起记录，迁移到项目时先在小规模上做对照。

## 原始论文

- **标题**：What matters when building vision-language models?
- **作者**：Hugo Laurençon, Léo Tronchon, Matthieu Cord, Victor Sanh
- **发表**：NeurIPS 2024（2024）
- **arXiv**：[abs/2405.02246](https://arxiv.org/abs/2405.02246)
- **PDF**：[arxiv.org/pdf/2405.02246](https://arxiv.org/pdf/2405.02246)

## 官方资源

- [官方技术文档（Hugging Face Idefics2）](https://huggingface.co/docs/transformers/en/model_doc/idefics2)
- [官方权重（Idefics2-8B）](https://huggingface.co/HuggingFaceM4/idefics2-8b)
- [官方代码路径（Transformers Idefics2）](https://github.com/huggingface/transformers/tree/main/src/transformers/models/idefics2)

## 学习仓库与补充资料

- [Hugging Face Idefics2 文档](https://huggingface.co/docs/transformers/en/model_doc/idefics2)
- [Idefics2 模型卡](https://huggingface.co/HuggingFaceM4/idefics2-8b)

## 读完要能回答

1. Idefics2 在视觉编码器、连接器和语言模型上做了哪些选择？
2. 为什么“全自回归 + LoRA”可能优于复杂的交叉注意力结构？
3. 视觉 token 数量与 OCR/文档能力是什么关系？
4. 训练数据质量和数据配比比单纯扩大模型更重要的依据是什么？
5. 论文里的哪些结论迁移到自己的项目时要重新验证？

## 机制实验（本地可跑）

实现两种最小的视觉-语言融合方式：cross-attention 和 token-concatenation；在同一组 CIFAR-10 图像/文本上对比参数量、token 数、loss 与冻结/解冻策略。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：17 · Prismatic VLMs](../17-prismatic-vlms/README.md) · [下一站：19 · LLaVA-OneVision →](../19-llava-onevision/README.md)
