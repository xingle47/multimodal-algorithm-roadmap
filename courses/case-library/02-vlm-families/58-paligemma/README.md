# 58 · PaliGemma

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**PaliGemma: A versatile 3B VLM for transfer**

> **提示**：原清单里的 “PileGemma” 按公开资料应指 Google 的 PaliGemma；本目录统一使用 PaliGemma。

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
- [原始论文详解](paper/README.md)

## 为什么读它

PaliGemma 用 SigLIP + Gemma-2B 构成 3B 级 VLM，强调 transfer 和多任务 token 设计，适合学习轻量 VLM 的微调配方。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：PaliGemma: A versatile 3B VLM for transfer
- 作者：Lucas Beyer 等（Google DeepMind）
- 发表：arXiv preprint / 技术报告（2024）
- arXiv：<https://arxiv.org/abs/2407.07726>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

PaliGemma 要解决的是“可迁移的通用图文底座”这一问题，而不是通用对话。此前的工作大致分两类：一类是面向对话的通用视觉语言模型，模型大、依赖指令数据；另一类是面向单一任务（检测、分割、OCR、视觉问答）的专用模型，各自训练、难以复用。PaliGemma 的假设是：如果一个约 3B 参数的模型在足够多样的图文任务上做过统一预训练，就能用很少的下游数据微调出强任务模型。由此它要解决三个具体问题：如何把图像理解与文本生成放进同一个目标；如何用语言模型统一表示检测框和分割掩码这类非文本输出；以及如何设计一个既能迁移、又能高效部署的模型结构。

### 2. 核心贡献

论文贡献主要有：提出由 SigLIP 视觉编码器与 Gemma-2B 解码器组成的约 3B 参数 PaliGemma；采用 prefix-LM 目标，使图像和提示词组成的前缀可以做双向注意力，答案部分保持因果生成；在词表中引入 location token 与 segmentation token，把检测框和掩码转化为离散 token 序列，从而与语言建模目标统一；构建并公开覆盖图像描述、视觉问答、检测、分割、OCR 等多任务的预训练数据混合；系统评估同一底座在大量下游任务上的迁移效果，并开源模型权重。

### 3. 方法与结构

模型结构是“视觉编码器加语言解码器”。图像先由 SigLIP 编码器处理：输入 $224\times 224$ 的图像被切成 $14\times 14$ 的 patch，得到约 256 个 patch token，再经线性投影映射到语言模型维度。文本提示和答案由 Gemma 分词器编码；训练时把图像 token 序列放在前面，后面接任务提示与答案。关键在于注意力掩码：
$$ M_{ij}=0 \iff (i,j\in\mathrm{prefix}) \ \lor\ (i\ge P,\ j\le i). $$
这里 $M_{ij}=0$ 表示允许注意，$P$ 是前缀长度。前缀内部的图像与提示词可以互相看见，答案部分只看到自己和之前的 token，这样既让模型充分理解输入，又保持自回归生成的因果性。若答案为 $y_1,\dots,y_T$，损失只在答案区间计算：
$$ \mathcal{L}=-\sum_{t=1}^{T}\log p(y_t\mid \text{prefix}, y_{<t}). $$
检测框通过 location token 表示：论文使用 1024 个位置词元，把归一化坐标 $(x_1,y_1,x_2,y_2)$ 量化到对应的桶，一个框用 4 个位置 token 依次表示，输出因此仍是普通的 token 序列。分割掩码用一组固定的 segmentation token 编码，解码端再由这些 token 还原掩码。这样，检测和分割不再是独立的预测头，而是与文本共享同一个词表和同一个下一个 token 目标，模型只需通过提示词切换任务。

### 4. 数据、训练与实验设置

数据与训练分为两个层面。预训练数据以大规模图文对为主，并混入 OCR、视觉问答、检测、分割等多任务数据；微调阶段则按任务格式把数据组织成“提示词加答案”，提示词显式告诉模型要做什么。PaliGemma 发布时包含预训练版本与经过多任务微调的 PaliGemma-FT，后者覆盖图像描述、视觉问答、检测、分割、OCR 等类型。训练使用前缀语言建模目标，只对答案 token 计算损失，图像 token 与提示词不计入损失。评测时，作者关注的是迁移：在少量目标数据上微调后能否达到或超过专用模型，以及同一模型在多任务提示下是否稳定。

基线包括同规模的视觉语言模型和若干更大的通用模型，比较维度既有零样本或少样本，也有针对任务的微调结果。由于各类任务的输出格式不同，作者为每类任务设计了提示模板，例如视觉问答用问句、检测用检出目标描述、分割用目标名。这一点在复现时非常重要：PaliGemma 不是“直接聊天”的模型，任务提示本身就是接口的一部分。

### 5. 主要结果与证据

论文的主要结论是：一个约 3B 的预训练底座，经过少量任务数据微调后，在图像描述、视觉问答、检测、分割和 OCR 等多类任务上都能取得有竞争力的结果，说明 prefix-LM 与多任务预训练确实提供了可迁移的通用表示。定位与分割任务的结果表明，把几何输出离散成位置与分割 token 后，模型可以在不增加专用检测头的情况下统一处理不同任务，这与依赖自然语言输出框坐标的路线形成对比。论文还比较了数据配比与分辨率的影响，显示多任务混合数据和合适的图像分辨率对迁移效果重要。

需要强调的是，这些结果是在特定微调配方下取得的，PaliGemma 的优势在于“底座加微调”的性价比，而不是零样本对话能力。因此证据更应被理解为：统一目标、离散化几何 token 与多任务数据结合，能让一个中等规模模型覆盖大量视觉任务；具体到某个任务的强弱，仍取决于微调数据和分辨率设置。

### 6. 局限与影响

PaliGemma 的局限包括：3B 规模限制了世界知识和复杂推理，不适合承担通用对话；输出依赖任务提示，换任务需要换提示或微调；位置 token 的离散化带来量化误差，坐标精度受桶数限制；分割 token 占用序列预算，掩码质量受表示能力约束；固定分辨率的预训练版本在极小文字和细粒度场景上不如更高分辨率方案。另外，网页文本和多任务数据中固有的偏差也会被模型继承。

后续的 PaliGemma 2 扩大了模型规模并加入更高的输入分辨率选项，正是对这些限制的回应。影响方面，PaliGemma 把“prefix-LM 加专用任务 token”的组合做成可复用的开源底座，被大量下游工作和工具链采用，也让“一个预训练模型加少量微调”的迁移思路在视觉语言模型中流行起来。对工程实践而言，它提醒我们：统一词表和统一目标能简化多任务系统，但任务提示与输出格式的设计同样决定模型是否好用。

### 7. 阅读路线与思考题

建议先读摘要与引言，弄清“可迁移底座”的定位；再读 prefix-LM 的掩码示意与损失函数，确认前缀双向、后缀因果的边界；然后读 SigLIP 与 Gemma 的初始化、位置 token 与分割 token 的构造；接着看预训练数据混合与迁移实验，注意区分零样本、少样本和微调结果；最后读局限，并对照 PaliGemma 2 的变化。

思考题：（1）prefix-LM 与因果语言模型的掩码差别是什么，为什么图像和提示词可以用双向注意力？（2）检测框为什么能用 4 个位置 token 表示，量化桶数如何影响精度？（3）分割 token 与位置 token 在词表占用和输出长度上各有什么代价？（4）同一个底座在多个任务上迁移时，提示模板为什么是接口的一部分？（5）若要部署到 OCR 或小目标检测场景，应优先提高分辨率、增加位置词元，还是换更大的模型？

## 官方资源

- [官方代码（google-research/big_vision）](https://github.com/google-research/big_vision)
- [官方技术文档（PaliGemma）](https://ai.google.dev/gemma/docs/paligemma)
- [官方权重（PaliGemma-3B-PT-224）](https://huggingface.co/google/paligemma-3b-pt-224)

## 学习仓库与补充资料

- [Hugging Face 官方博客：PaliGemma](https://huggingface.co/blog/paligemma)
- [Big Vision 中的 PaliGemma README](https://github.com/google-research/big_vision/tree/main/big_vision/configs/proj/paligemma)

## 读完要能回答

1. SigLIP 相比 CLIP 的视觉-语言预训练目标有什么不同？
2. PaliGemma 的 3B 参数由哪些模块组成？
3. location/segmentation 专用 token 如何表示检测框和掩码？
4. 为什么特别强调 transfer 和 fine-tuning recipe？
5. PaliGemma 与 LLaVA-1.5 的结构、训练数据和部署成本有什么差别？

## 机制实验（本地可跑）

用 transformers 加载 PaliGemma-3B-PT-224 做 caption/VQA；用 LoRA 在一个小型检测/定位或 OCR 任务上微调；对比 224 与 448 输入分辨率的效果与显存。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：57 · DeepSeek-VL](../57-deepseek-vl/README.md) · [下一站：59 · Seed1.5-VL →](../59-seed1.5-vl/README.md)
