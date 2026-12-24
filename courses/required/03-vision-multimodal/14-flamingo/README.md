# 14 · Flamingo

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**Flamingo: a Visual Language Model for Few-Shot Learning**

> **提示**：Google DeepMind 没有公开 Flamingo 官方权重和训练代码；本课程以 OpenFlamingo 这一 PyTorch 复刻为主，并保留 lucidrains 的轻量教学实现。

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

Flamingo 是 few-shot VLM 的里程碑：视觉编码器 + Perceiver Resampler + 门控交叉注意力 + 冻结 LLM，用交错图文序列处理多图/视频。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

很多视觉任务只有很少的标注样本。理想的模型应该像对话模型一样，看几张示例图就能回答新问题，而不必每个任务都重新训练。Flamingo 的目标是构建一个“视觉语言模型”，能够处理任意交错排列的图像和文本，并在少样本甚至零样本条件下完成新任务。

它面对的技术难题是：视觉编码器输出的图像 token 数量随分辨率变化，无法直接塞进固定上下文的语言模型；而且直接微调一个大的 LLM 会破坏它的语言能力、训练成本也高。Flamingo 的答案是：冻结视觉编码器和 LLM，用 Perceiver Resampler 把任意长度的视觉特征压成固定数量的视觉 token，再在 LLM 的若干层中插入“门控交叉注意力”层，让文本 token 在生成时按需读取最近的图像。门控初始化为 0，保证训练开始时模型行为与原 LLM 一致，再逐步学会使用视觉信息。

## 2. 前置知识

- 交叉注意力：$\mathrm{Attn}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt d)V$。在 Flamingo 中 query 是文本 token，key/value 是图像 token。
- Perceiver / latent query：少量可学习 query 读取长序列，把长序列压成固定长度。这是本课上一站“多模态融合”主题的延伸。
- Transformer 残差与 LayerNorm。
- 门控（gating）：用一个可学习参数或网络对某条通路加权，可控制其强弱。
- 自回归生成与少样本上下文：把示例“图像-文本”交替拼接在 prompt 中，模型照模式续写。
- 冻结策略：视觉编码器、LLM 参数不更新，只训练中间模块。

## 3. 核心概念与公式

**Perceiver Resampler**：设视觉编码器输出 $X\in\mathbb{R}^{N\times d}$，$N$ 可变；可学习 query 为 $Q\in\mathbb{R}^{L\times d}$，$L$ 固定。一层 resampler 可写为

$$
Q \leftarrow Q + \mathrm{Attn}(Q, X, X)
$$

多层、多头、带 FFN 与 LayerNorm 之后输出固定 $L\times d$。这样无论图像 token 是 16 还是 16,384 个，进入 LLM 的视觉 token 都是 $L$ 个。注意力矩阵大小是 $L\times N$，因此输入越长，每层读取的成本越高，但输出长度恒定。

**门控交叉注意力**：在 LLM 的 Transformer 块之间插入一个新层。设文本 token 表示为 $H\in\mathbb{R}^{T\times d}$，视觉 token 为 $V\in\mathbb{R}^{L\times d}$，则

$$
H' = H + \tanh(\alpha)\cdot \mathrm{Attn}(H, V, V)
\]

其中 $\alpha$ 是每一层、每个维度的可学习参数，$\tanh(\alpha)$ 把门控限制在 $(-1,1)$ 内。初始化 $\alpha=0$ 时 $\tanh(0)=0$，于是 $H'=H$，训练开始时视觉通路完全关闭，冻结 LLM 的原有函数不变；梯度会推动 $\alpha$ 离开 0，模型逐渐打开视觉通路。用 $\tanh$ 而不是直接乘 $\alpha$，可以让门控幅度有界，避免训练中门控无限增大导致不稳定。

**交错图文序列**：Flamingo 把一张图（经 resampler 后的 $L$ 个 token）和一段文本拼成交错序列，并用特殊符号标记图像位置。生成时文本 token 可以 attends 到最近的前序图像 token；通过把若干“图-文”示例放进上下文，模型可以做 few-shot 学习。这要求注意力 mask 设计成“文本能看图像、图像不看文本”，同时保持 LLM 原有的因果语言建模结构。

## 4. 模型结构 / 算法流程与数据流

完整 Flamingo 的结构是：视觉编码器 → Perceiver Resampler → 插入到冻结 LLM 多个层的 gated cross-attention。视觉编码器和 LLM 都冻结，训练的是 resampler、门控交叉注意力以及少量相关参数。论文使用 64 个视觉 query token（本课程提示官方未公开权重和训练代码，本地以 OpenFlamingo 等复刻为主）。

本课简化实现的数据流：

```text
图像 (B,3,32,32)
  → PatchEmbed(8×8) → (B,16,64)     16 个视觉 token
  → PerceiverResampler：4 个 query 读取 16 个 token → (B,4,64)
文本 prompt (B,L) → 字符 embedding + 位置 embedding → (B,L,64)
GatedCrossAttention：
  Q = 文本，K/V = 4 个视觉 token
  out = text + tanh(gate) * attn(Q,K,V) → (B,L,64)
masked mean pool → (B,64) → Linear → (B,10)
```

对应代码：`PatchEmbed` 用 8×8、stride 8 的卷积把 32×32 图变成 4×4 的 token 网格；`PerceiverResampler` 保存形状 `(1,4,64)` 的 query，先用 LayerNorm，再对视觉 token 做交叉注意力、输出投影；`TextEncoder` 是字符 embedding 加位置；`GatedCrossAttention` 里 `gate = nn.Parameter(torch.zeros(d_model))`，前向计算 `text + torch.tanh(gate) * out`；`MiniFlamingo` 把视觉 token 降到 4 个后再与文本交互，最后池化分类。

## 5. 训练目标与推理流程

训练时，Flamingo 使用图文交错数据（例如带有描述文本的图像）做下一 token 预测，但只对文本位置计损失，图像 token 只是条件。这样模型学到“在给定前序图文时如何续写文字”。冻结视觉编码器和 LLM 降低了训练成本，门控从 0 开始使得模型初始等价于纯语言模型，视觉信息逐步被引入。

推理时，给模型若干“图像 + 问题”的示例作为上下文，最后一张图与问题作为查询，模型自回归生成答案。因为视觉 token 通过交叉注意力进入，模型不需要为每个新任务更新参数即可利用示例中的信息，这就是 few-shot 能力。实际工程中可用 KV cache 加速生成，减少重复计算。

本课实验不是生成任务，而是 CIFAR-10 分类，以验证结构与梯度：`MiniFlamingo(d_model=64)` 有 54,410 参数；prompt 为 `what is in this image?`；视觉 token 从 16 压到 4；batch=64，12 个 epoch；最终测试准确率 0.2930，测试损失 1.9338。检查输出：`logits_shape=(64,10)`、`gate_grad=True`；`gate_abs` 从 0 增加到约 0.0498，说明视觉通路确实被打开了。准确率不高，是因为没有真正的语言模型、视觉只用 4 个 query、文本固定且全部组件从零训练；本实验的意义是验证 resampler 与门控的实现。

## 6. 关键设计取舍与常见误区

第一，冻结 LLM 的目的是保留语言能力和降低训练成本，而不是说视觉信息不重要。视觉通路通过新插入的层和门控学习；这些新层初始为“恒等”，故冻结模块的行为在初始化时不受破坏。冻结视觉编码器同样避免高成本改造，并复用已有的强视觉表征。

第二，门控初始化为 0 的意义容易被误解。它并不表示“视觉永远不参与”，而是让训练从语言模型的状态平滑出发：一开始梯度先调整 $y + \tanh(\alpha)\cdot attn$ 中的注意力输出和 $\alpha$，随着 $\alpha$ 变大，视觉影响增强。如果初始化为 1，视觉通路在训练初始就强力加入，可能让 LLM 的表征受到扰动，收敛更困难；若使用无界 gate，训练中也可能发散。$\tanh$ 提供平滑和有界。

第三，Resampler 与 Q-Former 相似但有区别：二者都用可学习 query 读取视觉特征，但所在的模型与训练目标不同。Flamingo 的 resampler 主要服务“冻结 LLM + 门控交叉注意力”的生成式架构，而 BLIP-2 的 Q-Former 结合对比、匹配、生成三目标预训练后再接入 LLM。

第四，交错序列允许模型处理多图、视频帧，但也带来注意力 mask 的复杂度：文本应看到哪些图像、图像之间是否互相注意、图像位置如何编码，都需要设计。若 mask 写错，模型可能“偷看”未来图像或无法利用示例。

第五，与 LLaVA 的差别：Flamingo 用 gated cross-attention 将视觉 token 插入已有 LLM 层，LLM 保持冻结，连接器（resampler）更重；LLaVA 用投影层把视觉 token 作为前缀拼进 LLM，并做指令微调。前者强调冻结与少样本，后者强调简单连接与指令数据。

## 7. 与本课机制实验的对应

`impl/core.py` 中每个类对应一个机制点：`PatchEmbed` 生成 `(B,16,D)` 的视觉 token；`PerceiverResampler` 用 4 个 query 做交叉注意力把 16 压到 4；`TextEncoder` 产生 prompt 的 token 表示；`GatedCrossAttention` 实现 `text + tanh(gate) * attn` 的门控残差；`MiniFlamingo.forward` 串起整条链路并用 `attention_mask` 做 masked mean。

`run.py` 的检查点：`visual_tokens=16`、`queries=4`、`gate_init=0`，梯度检查得到 `logits_shape=(64, 10)` 与 `gate_grad=True`，确认门控参数确实收到梯度；训练中 `gate_abs` 由 0 上升到 0.0498，这与“gate 初始化为 0、训练逐步打开视觉通路”的设计一致。可按课程建议做消融：把 gate 初始化为 1 或非零，观察初始化时的 loss 与收敛；去掉 resampler、或改变 query 数；把门控改成直接乘 $\alpha$ 比较稳定性。记录这些变化对 shape、梯度和测试准确率的影响。

## 8. 自测与论文阅读提示

用课程问题自测：为什么 Flamingo 要冻结图像编码器和 LLM；Perceiver Resampler 如何把变长视觉特征压成固定数量 token；门控交叉注意力中的门控为什么初始化为 0；交错图文序列如何实现多图/视频输入；Flamingo 与 LLaVA 的连接方式有什么本质差别。再想一层：`tanh(gate)` 与直接 `gate` 的区别是什么？若 gate 初始化为 1 会怎样？

阅读论文时，先抓住“冻结大模型 + 冻结/轻量重采样 + 门控交叉注意力”的总体思路，再看门控公式和初始化，然后重点读少样本评估协议与交错序列的构造。Flamingo 的少样本结果来自其论文设定，本地课程没有复现这些规模，学习时应把机制理解与性能声称分开，具体实验数字回到论文核对。

## 原始论文

- **标题**：Flamingo: a Visual Language Model for Few-Shot Learning
- **作者**：Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc 等（Google DeepMind）
- **发表**：NeurIPS 2022（2022）
- **arXiv**：[abs/2204.14198](https://arxiv.org/abs/2204.14198)
- **PDF**：[arxiv.org/pdf/2204.14198](https://arxiv.org/pdf/2204.14198)

## 官方资源

- 这个主题没有独立官方代码仓库；以原始论文、官方模型仓库和下面的课程资料为主。

## 学习仓库与补充资料

- [OpenFlamingo：高 star PyTorch 复刻](https://github.com/mlfoundations/open_flamingo)
- [OpenFlamingo-4B-vitl-rpj3b-langinstruct 权重](https://huggingface.co/openflamingo/OpenFlamingo-4B-vitl-rpj3b-langinstruct)
- [lucidrains/flamingo-pytorch（轻量教学复刻）](https://github.com/lucidrains/flamingo-pytorch)

## 读完要能回答

1. 为什么 Flamingo 要冻结图像编码器和 LLM？
2. Perceiver Resampler 如何把变长的视觉特征压成固定数量的视觉 token？
3. 门控交叉注意力（gated cross-attention）中的门控为什么初始化为 0？
4. 交错图文序列如何实现多图/视频输入？
5. Flamingo 与 LLaVA 的连接方式有什么本质差别？

## 机制实验（本地可跑）

实现一个最小 Perceiver Resampler 和 gated cross-attention：视觉特征长度从 16 压到 4，门控从 0 初始化，用一个 CIFAR-10 小 batch 检查输出 shape 和梯度。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：13 · BLIP-2](../13-blip-2/README.md) · [下一站：15 · LLaVA →](../../04-vlm-training/15-llava/README.md)
