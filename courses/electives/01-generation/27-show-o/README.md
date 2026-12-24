# 27 · Show-o

> G · 生成模型（选修）　｜　选修　｜　主论文：**Show-o: One Single Transformer to Unify Multimodal Understanding and Generation**

> **提示**：Show-o 仓库同时包含 Show-o2 等后续版本；本地代码应记录克隆 commit 和示例版本，避免不同代际混淆。

## 先修

无

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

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

Show-o 用一个 Transformer 同时做多模态理解（自回归）和图像生成（离散扩散），是理解“统一理解与生成”路线的重要论文。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Show-o 用一个 Transformer 同时做多模态理解和图像生成：理解分支按文本自回归建模，生成分支按图像的离散扩散/掩码建模。它要回答的问题是：两种建模方式能否共享同一套 Transformer 参数；图像离散 token 和文本 token 如何共享词表、位置与注意力空间；两条损失如何加权；它与纯自回归统一模型（如 Chameleon 把图像也当 token 做 next-token 预测）以及解耦视觉编码的 Janus 路线有什么不同。机制实验实现一个双头 Transformer：共享 token/type/position embedding 和主干，文本头做自回归，图像头做掩码 token 重构，验证文本损失和图像损失都能反传到共享参数。

## 2. 前置知识

需要自回归语言模型的基本训练目标（交叉熵、teacher forcing、因果 mask）、masked language modeling 和 MAE 的“遮住一部分、预测被遮内容”的思想、VQ tokenizer 的概念，以及 Transformer 的注意力 mask、embedding、位置编码、类型编码。还要理解 softmax 归一化发生在哪个维度，以及为什么文本要因果而图像内部可以双向。官方 Show-o 使用预训练 Transformer 和 VQ tokenizer；本课用小型 Transformer 和简化的图像 token。

## 3. 核心概念与公式

设输入序列 token $X\in\mathbb{Z}^{B\times S}$，`image_mask` 是 $(B,S)$ 的布尔张量，标记哪些位置是图像 token。输入表示是

$$
x=\mathrm{token\_embedding}(X)+\mathrm{type\_embedding}(\mathrm{image\_mask})+\mathrm{pos\_embedding}(\mathrm{pos})
$$

形状 $(B,S,D)$。本课文本词表 23、图像词表 64，共享的 `token_embedding` 有 87 个词；图像 token 在共享词表中的编号从文本词表之后开始。理解分支给入“全部图像 token + 文本 token”，文本头对每个文本位置输出下一个文本 token 的分布；生成分支给入“文本条件 token + 随机/固定 mask 的图像 token”，图像头在图像位置预测被遮住的颜色 token。两条损失分别是

$$
L_{\mathrm{text}}=-\sum_{t\in\mathrm{text}}\log p_\theta(x_t\mid x_{<t},I),\qquad L_{\mathrm{img}}=-\sum_{i\in\mathrm{mask}}\log p_\theta(\mathrm{image}_i\mid\text{可见 token 和文本条件})
$$

本课的生成分支没有实现完整的离散扩散采样调度，而是用固定的 checkerboard 50% mask 和 masked token 重构作为代理；它验证的是“掩码预测头能和自回归头一起训练”，而不是完整生成质量。总损失取 $L=L_{\mathrm{text}}+L_{\mathrm{img}}$（两个权重都为 1）。网络的自定义 omni-attention mask 决定可见性：文本 query 能看所有图像 token 和它之前的文本 token；图像 query 能看所有图像 token 和位于它之前的文本 token；PAD 不能作为 key。代码里的写法是 `allowed_text = img_k | (text_k & (kj <= qi))`、`allowed_image = img_k | (text_k & (kj < qi))`，再按 query 类型选择、去掉 PAD key，并在 PyTorch 里用 True 表示禁止（blocked）。这个 mask 同时保证文本的因果性和图像内部的双向性，也避免生成时图像位置偷看后面的文本。

共享词表和位置空间的含义要理解到位：文本和图像都是同一条序列中的 token，只是类型 embedding 不同、使用的预测头不同；位置编码让模型知道先后顺序，type embedding 让模型知道当前是哪种模态。官方 Show-o 的图像 token 来自 VQ tokenizer，生成分支是离散扩散；本课为教学把图像 token 简化成 $4\times4$ patch 的平均 RGB 每通道 2 bit，共 64 种颜色 token。

## 4. 模型结构 / 算法流程与数据流

`OmniBlock` 是带自定义 3D 多头注意力 mask 的 Transformer block：pre-norm 自注意力、残差、pre-norm FFN、残差。`ShowODualHead` 包含共享的 `token_embedding`（text_vocab+image_vocab）、`type_embedding`（2 种类型）、`pos_embedding`（max_len=80）、2 层 `OmniBlock`、输出 LayerNorm，以及 `text_head`（输出文本词表 logits）和 `image_head`（输出图像 token logits）。`forward(tokens, image_mask)` 返回两个 logits，形状都是 $(B,S,V_{\mathrm{text}})$ 和 $(B,S,V_{\mathrm{image}})$；`_attn_mask` 构造 $(B\cdot H,S,S)$ 的 bool mask。

本课数据流：CIFAR 图像按 $4\times4$ patch 得到 64 个图像 token；文本是类名字符，文本长度 11；理解输入为 `[图像 64] + [文本 11]`，生成输入为 `[文本条件] + [mask 后的图像 token]`。`run.py` 每个 batch 先算 text loss，再用固定 mask 算 image loss，相加后反向；第一步检查共享 embedding 的梯度：text_grad_norm=0.048573，image_grad_norm=0.097888，两条损失的梯度都非零。官方 Show-o 的完整流程则是：预训练 Transformer 编码多模态序列，文本位置用 next-token 预测，图像位置用离散扩散的 mask 预测；生成时迭代地解码/去噪图像 token，再由 tokenizer 还原像素。

## 5. 训练目标与推理流程

训练是两条损失联合优化，文本侧是标准自回归交叉熵（因果），图像侧是 masked token 的交叉熵（只算被 mask 位置）。本课设置 8 个 epoch、batch=64、AdamW lr=2e-3，结果 `text_acc=0.8714`（非 PAD 文本 token 准确率）和 `image_acc=0.4806`（masked 图像 token 准确率）。推理时文本分支自回归生成；图像分支如果要真正生成图像，需要定义迭代 mask/去噪的采样过程，本课没有实现，`image_acc` 只是固定 checkerboard mask 上的 masked token 类别准确率，不是 FID 之类的生成指标。

一个容易被忽略的点是训练/推理一致性：训练时图像侧用 mask 重构，模型看到一部分可见 token；推理时也要按同样的 mask 分布逐步补全。若训练 mask 固定而推理 mask 分布变化，性能会下降。本课的固定 mask 简化了这个变量，适合验证机制，不适合评价生成质量。

## 6. 关键设计取舍与常见误区

第一，自回归适合文本，因为文本有自然顺序、需要因果依赖；离散扩散/掩码建模适合图像，因为图像 token 没有天然的朗读顺序、并且可以用双向上下文并行地去噪。代价是图像生成需要多步迭代采样，速度受步数影响。第二，统一 Transformer 并不等于统一建模目标：Show-o 共享主干，却保留文本 AR 和图像 masked diffusion 两种损失；这与纯自回归统一模型不同，后者对图像也做 next-token，顺序选择敏感、可能不利于全局结构。第三，共享词表/位置和 type embedding 让不同模态在同一序列里交互，但两路损失可能互相干扰，损失权重、mask 比例、序列排布都会影响平衡。第四，图像 token 的质量是上限：本课 6-bit 颜色 token 丢掉大量细节，所以 image_acc 有限；换成真实 VQ tokenizer 会改善重建质量，但会带来更大的词表、codebook 和更复杂的训练。第五，注意力 mask 很容易写错：文本 query 不能看未来文本，图像 query 不能看未来文本，PAD 不能做 key；`True` 表示禁止还是允许取决于 PyTorch API，混用会造成泄漏或输出全空。第六，`image_acc` 是 masked token 的类别准确率，推理生成还涉及 mask 调度和采样，不能把重构准确率当作生成质量。第七，官方仓库包含 Show-o 与 Show-o2 等后续版本，代码结构、tokenizer 和训练配方不同，读代码时应确认版本，不要把不同代际混在一起。

## 7. 与本课机制实验的对应

`OmniBlock` 提供带 omni-attention mask 的 Transformer；`ShowODualHead._attn_mask` 实现文本因果、图像双向的可见性规则；`forward` 返回 `text_head(x)` 和 `image_head(x)` 两套 logits。`run.py` 构造文本/图像 token、计算两条损失并检查共享 embedding 梯度。`impl/results.md` 输出：模型参数 83,543，text_vocab=23，image_vocab=64，text_len=11；第一步 `text_grad_norm=0.048573`、`image_grad_norm=0.097888`；8 个 epoch 后 `text_acc=0.8714`、`image_acc=0.4806`。这验证了：两条损失都经过共享 token_embedding 反传，共享主干同时被两种目标训练；图像 token 是 $4\times4$ patch 平均 RGB 的 6-bit 颜色码，不是真实 VQ token；`image_acc` 是固定 mask 上的预测准确率，不是生成质量。与官方实现的差异见 `impl/README.md`：官方用大规模 VQ tokenizer、预训练 Transformer 和真实生成训练，本课用小模型、CIFAR 子集和简化 token；没有完整离散扩散调度、CFG 和生成评测。

## 8. 自测与论文阅读提示

合上讲义回答 README 的五个问题：自回归和离散扩散分别适合什么模态；Show-o 如何在一个 Transformer 中切换两种建模；图像与文本 token 如何共享词表和位置空间；统一理解与生成时 loss 如何加权；Show-o 与 Chameleon/Janus 的差异。阅读《Show-o: One Single Transformer to Unify Multimodal Understanding and Generation》（arXiv:2408.12528），重点看统一 Transformer 的结构、文本/图像两种目标的训练方式、图像 tokenizer 和生成采样；再对照 Chameleon 的纯自回归路线和 Janus 的解耦视觉编码路线，比较统一的好处与代价。自测时请能写出 `_attn_mask` 中文本表格和图像表格各自的可见条件，解释为什么 image query 用 `kj < qi` 而不是 `kj <= qi`，以及为什么 `text_acc` 和 `image_acc` 不能直接换算成生成性能。

## 原始论文

- **标题**：Show-o: One Single Transformer to Unify Multimodal Understanding and Generation
- **作者**：Jinheng Xie, Weijia Mao, Zechen Bai, David Junhao Zhang, Weihao Wang, Kevin Qinghong Lin, Yuchao Gu, Zhijie Chen, Zhenheng Yang, Mike Zheng Shou
- **发表**：ICLR 2025（2024）
- **arXiv**：[abs/2408.12528](https://arxiv.org/abs/2408.12528)
- **PDF**：[arxiv.org/pdf/2408.12528](https://arxiv.org/pdf/2408.12528)

## 官方资源

- [官方代码（showlab/Show-o）](https://github.com/showlab/Show-o)
- [官方权重（showlab/show-o）](https://huggingface.co/showlab/show-o)

## 学习仓库与补充资料

- [Show-o 官方仓库](https://github.com/showlab/Show-o)
- [Show-o 模型卡](https://huggingface.co/showlab/show-o)

## 读完要能回答

1. 自回归建模和离散扩散建模分别适合什么模态？
2. Show-o 如何在一个 Transformer 中切换两种建模方式？
3. 图像离散 token 与文本 token 如何共享词表/位置空间？
4. 统一理解与生成时，loss 如何加权？
5. Show-o 与纯自回归统一模型（如 Chameleon/Janus）的差异是什么？

## 机制实验（本地可跑）

实现一个最小“自回归头 + 离散掩码/扩散头”的双头 Transformer，用 CIFAR-10 小样本验证文本 token loss 和图像 token loss 能同时反传。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：26 · Florence-2](../26-florence-2/README.md) · [下一站：28 · Janus →](../28-janus/README.md)
