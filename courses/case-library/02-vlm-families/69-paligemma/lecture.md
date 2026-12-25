# 69 · PaliGemma 知识点与原理讲解

## 1. 这课解决什么问题

PaliGemma 是 Google 的 3B 级视觉-语言模型，目标不是单一对话，而是“可迁移”：一个预训练好的图文底座，用少量下游数据微调就能做 caption、VQA、检测、分割等任务。课程 README 关注五个问题：SigLIP 与 CLIP 的预训练目标有什么不同；3B 参数由哪些模块组成；location/segmentation 专用 token 如何表示检测框和掩码；为什么强调 transfer 与微调配方；它与 LLaVA-1.5 在结构、数据和部署成本上的差别。机制实验只抓最核心的结构——prefix-LM 的注意力掩码。

## 2. 前置知识

需要 Transformer 自注意力、因果掩码、padding mask、softmax 与层归一化；知道图像切成 patch 后每块投影为一个 token；知道分类头与交叉熵、sigmoid 函数。还要能区分 encoder-only（双向）与 decoder-only（因果）两种掩码，并理解 prefix-LM 是二者的混合：给定前缀内部双向，生成部分因果。

## 3. 核心概念与公式

定义序列 $S$：前 $P$ 个 token 是 prefix（本课为 64 个图像 token 加 $L$ 个 prompt 字符 token），最后 1 个是 `[ANSWER]`；真实生成则答案有多个 token。掩码 $M\in\{0,1\}^{S\times S}$，$1$ 表示禁止注意：$i<P$ 且 $j<P$ 时 $M_{ij}=0$（prefix 双向）；$i\ge P$ 且 $j\le i$ 时 $M_{ij}=0$（答案因果）；其余为 $1$。注意力写成 $\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d}+M)V$。若答案有多个 token $y_1,\dots,y_T$，则 $L=-\sum_t\log p(y_t\mid\mathrm{prefix},y_{<t})$；本课把生成简化成单 token 十分类，answer 位置隐状态经 head 得 logits $o\in\mathbb{R}^{10}$，用交叉熵 $L_{\mathrm{CE}}=-\sum_c\mathbf{1}[y=c]\log\mathrm{softmax}(o_c)$。

SigLIP 对每个图像-文本对 $(x_i,t_j)$ 定义 $y_{ij}=+1$（配对）或 $-1$（不配对），损失 $L=-\frac{1}{B^2}\sum_{i,j}\log\sigma\big(y_{ij}(\exp(\tau)x_i\cdot t_j+b)\big)$。CLIP 则把 batch 内相似度做横向 softmax 交叉熵；SigLIP 对每一对独立做二分类，不要求对整个 batch 归一化，$\tau$ 与 $b$ 可学习。PaliGemma 的视觉塔使用预训练 SigLIP。

Location token：把检测框 $(x_1,y_1,x_2,y_2)$ 的每个坐标量化到离散 bin，再用 4 个专用 token 依次表示；输出是 token 序列，不是可解析的坐标文本，因此能与自回归目标统一。Segmentation token 用固定数量的专用 token 作为掩码的词表码字，解码端再还原成掩码。本课不实现这两类 token，只实现 prefix mask。

## 4. 模型结构 / 算法流程与数据流

`core.py` 的 `PatchEmbed` 用 Conv2d(3→64,k=4,s=4)，$32\times32$ 得 $8\times8=64$ 个 $(B,64)$ token。`MiniPaliGemma` 含字符 `text_embedding`（padding_idx=0）、可学习 `answer_token` $(1,1,64)$、长度 $64+32+1$ 的绝对 `pos_embed`。前向时图像 $(B,64,64)$ 拼接 prompt $(B,L,64)$ 与 answer $(B,1,64)$ 得 $(B,64+L+1,64)$，加位置编码，调用 `prefix_mask` 生成 $(S,S)$ 掩码，再把文本 padding 与图像/答案两段拼成 `src_key_padding_mask`，送入 2 层 4 头、FFN 宽 128 的 TransformerEncoderLayer（pre-norm），最后取末位 $(B,64)$ 过 LayerNorm 与 Linear 得 $(B,10)$。真实 PaliGemma 是 SigLIP 视觉编码器加 Gemma-2B 解码器，约 3B 参数；vision tower 输出 patch 序列经 projector 对齐到 LLM 维度，图像 token 位于 prompt 之前，后面接任务文本与答案。

## 5. 训练目标与推理流程

本课用交叉熵训练，AdamW、lr=2e-3、batch=64、10 epochs；`results.md` 给出 77,962 参数，最终 test_acc=0.3496、test_loss=1.8301，单轮最高为 epoch 6 的 0.3711。真实训练是前缀语言建模：只在答案区间计算逐 token 交叉熵，prefix 不计损失；推理时先 prefill 图像与 prompt，再按因果顺序生成答案 token，可用 KV cache 复用前缀。分类实验只需一次前向取 answer 位置，生成式实验则要循环采样。

## 6. 关键设计取舍与常见误区

Prefix 双向与 answer 因果的划分是核心：prefix 已知，允许双向不会泄漏未来答案；answer 必须因果，否则训练时会看到答案本身。常见错误是把双向掩码铺到 answer 上，造成训练-推理不一致。第二，本课用一个 `[ANSWER]` 做分类，真实模型是多个文本 token，需把分类头换成词表 softmax 并维护 KV cache，不能把单 token 分类当成生成。第三，location token 的离散化带来量化误差，但避免坐标文本的长度与解析歧义；segmentation token 会占用序列预算。第四，强调 transfer 是因为它提供通用预训练表示和多任务 token 接口，下游微调只需少量数据；这不等于不微调就擅长所有任务。第五，与 LLaVA-1.5 相比，PaliGemma 用 SigLIP+Gemma-2B 和 prefix-LM，模型更小、训练与部署成本更低，但数据配方和任务 token 设计不同，不能只凭参数量比较能力。

## 7. 与本课机制实验的对应

`PatchEmbed` 对应 SigLIP 的 patch 化；`MiniPaliGemma.prefix_mask` 生成 $(S,S)$ 布尔掩码；`forward` 拼接图像、字符 prompt、answer 并接入 `src_key_padding_mask`；`head` 输出 10 类。`run.py` 在 CIFAR-10 tiny 上以固定 prompt `what is in this image?` 训练并评估。实验目的是验证“prefix 双向、answer 因果”的 mask 能正确前向与反向传播，0.35 的分类精度只是结构跑通的旁证。可以做的消融：把 prefix 也改成因果、去掉 padding mask、把 answer 换成多个可学习 token 再平均；失败样例可记录 prompt 长度与 padding 处理不一致时的性能波动。

## 8. 自测与论文阅读提示

回答 README 的六个问题：Prefix-LM 与 causal LM 的 mask 差异；prefix 双向的理由；answer 需要独立位置的原因；location token 如何表示检测框；SigLIP 与 CLIP 损失的差异；如何把 ANSWER 分类器推广为文本生成。读 arXiv:2407.07726 时，先看图 1 的任务示例与 prefix-LM 示意，再读 SigLIP/Gemma 初始化与 token 设计，随后看预训练数据混合和迁移实验，最后读 location/segmentation 微调。配合本地 `code/pytorch-paligemma` 与 `code/transformers-paligemma`，重点核对 `processing_paligemma.py` 如何插入图像 token；再思考迁移到项目时，任务输出应做成专用 token 还是自然语言文本。
