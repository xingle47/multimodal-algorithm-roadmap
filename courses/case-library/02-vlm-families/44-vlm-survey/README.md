# 44 · VLM 入门综述

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**An Introduction to Vision-Language Modeling**

> **提示**：这是综述，没有独立官方代码仓库。把它当作地图，不要当作逐行复现的论文。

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

先把领域地图搭起来：有哪些范式、常用任务、数据、训练目标和评测，哪些问题尚未解决。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

这篇综述不是某一篇论文的复现，而是一张领域地图：有哪些范式、任务、数据、训练目标和评测，哪些问题还没解决。本课用一个早期融合的迷你模型把“视觉 token 和文本 token 进入同一个 Transformer”这条路线跑通，帮助读者把地图上的概念落到张量形状和代码上。

## 1. 这课解决什么问题

视觉语言模型（VLM）要回答两个问题：视觉信息怎样进入语言模型，以及图像和文本在哪一步交换信息。综述把常见路线分成对比式（contrastive）、掩码式（masked）、生成式（generative）等范式，并讨论图像-文本预训练、视觉指令微调和多模态 RLHF 的关系。读者需要能比较 CLIP、BLIP、BLIP-2、LLaVA 到 Qwen/InternVL 的演进，理解常见评测覆盖的能力，并识别幻觉、数据泄漏、评测偏差和分辨率等局限。

本课不要求复现某个官方网络。它把综述中的“早期融合”抽出来：图像 patch 和文本 token 都先变成向量，加上模态类型标记，拼成一条序列，再一起做自注意力。这样能直观看到“图文在同一序列里交换信息”是什么样子，也能理解它和 LLaVA 的 projector、BLIP 的 cross-attention 有什么区别。

## 2. 前置知识

需要知道 Transformer 的自注意力、LayerNorm、残差、MLP 和位置编码；知道图像 patch 化与 token 序列；知道分类的交叉熵和 softmax。对比学习部分需要理解向量内积、余弦相似度和温度系数 $\tau$；生成式部分需要理解自回归分解 $p(y\mid x)=\prod_t p(y_t\mid y_{<t},x)$。还要区分“编码器输出向量”和“解码器生成文本”这两种接口。

评测方面，至少要知道 VQA 准确率、图像描述指标、检索的 Recall@K、定位的 mAP/IoU 等名词分别衡量什么。综述会讨论数据泄漏和评测偏差，因此读者应习惯问：评测集的图像是否出现在预训练数据里？模型是否只靠语言先验就能答对？

## 3. 核心概念与公式

**对比式。** 图像编码器 $f$ 和文本编码器 $g$ 分别把图像、文本映射到同一维度的向量空间，归一化后计算相似度 $s(I,T)=\cos(f(I),g(T))$。对一个 batch 的 $N$ 对图文，InfoNCE 损失为

$$
L=-\frac{1}{N}\sum_i\log\left[\frac{\exp(s(I_i,T_i)/\tau)}{\sum_j\exp(s(I_i,T_j)/\tau)}\right]
$$

通常还会做图像到文本、文本到图像的对称版本。它拉近匹配对、推远不匹配对，适合检索和零样本分类，但不直接生成文本。

**掩码式。** 对文本随机遮住一些 token，让模型根据上下文还原；对图像可以遮住 patch 做重建；也可以做图文匹配（判断一对图文是否匹配）的二分类。掩码式目标学习的是表示和对应关系，常用于预训练编码器。

**生成式。** 给定图像和指令，自回归地生成回答：$p(y\mid x)=\prod_t p(y_t\mid y_{<t},x)$。图像描述、VQA、指令微调都可以写成这个形式。视觉指令微调是在“图像 + 指令 $\to$ 回答”的数据上继续做下一个 token 的预测；多模态 RLHF 则在生成结果上引入奖励模型和策略优化，目标可写成最大化期望奖励并约束与参考策略的 KL 散度。三者是不同阶段：预训练提供视觉-语言对齐，指令微调教模型按格式回答，RLHF 进一步调整偏好，不能互相替代。

**早期融合。** 设图像 token 为 $X\in\mathbb{R}^{N\times D}$，文本 token 为 $Y\in\mathbb{R}^{L\times D}$，分别加模态类型向量 $e_{\mathrm{img}}$、$e_{\mathrm{txt}}$，再拼接成 $[\mathrm{CLS};X;Y]\in\mathbb{R}^{(1+N+L)\times D}$，加位置编码后送入 Transformer。自注意力让任意图像 token 与任意文本 token 直接交互。与之相对，晚期融合是各自编码后再拼接/打分；交叉注意力则是文本作为 query、图像作为 key/value。

## 4. 模型结构 / 算法流程与数据流

本课 `impl/core.py` 的 `EarlyFusionVLM` 数据流如下：

$(B,3,32,32)$ $\to$ `PatchEmbed`（$4\times4$ 卷积）$\to$ $(B,64,64)$

文本 `input_ids`（$(B,L)$）$\to$ `text_embed` $\to$ $(B,L,64)$

图像 token 加 `image_type`，文本 token 加 `text_type`；`cls_token` 扩展为 $(B,1,64)$；三者拼接：

$(B,1+64+L,64)$ $\to$ 加 `pos_embed` 的前 $1+64+L$ 个位置 $\to$ `TransformerEncoderLayer`（batch_first、pre-norm、GELU）$\to$ LayerNorm $\to$ 取 $[\mathrm{CLS}]$ $\to$ $\mathrm{Linear}(64,10)$。

`PatchEmbed` 用 `Conv2d(3,64,kernel=4,stride=4)` 把 $32\times32$ 变成 $8\times8$，再 flatten/transpose 成 64 个 token。`text_embed` 是字符级 Embedding，`padding_idx=0`；`pos_embed` 长度是 $1+64+32$，覆盖 $[\mathrm{CLS}]$、图像和最长文本。`attention_mask` 中文本 padding 位置为 True，拼上 $[\mathrm{CLS}]$ 和图像 token 的 False 后作为 `src_key_padding_mask`，避免 padding 参与注意力。`run.py` 的 `make_prompt` 把固定字符串 `"what is in this image?"` 转成 ids 和 mask，`evaluate` 统计 loss 与准确率。

综述中的其他路线可以放在同一张图上理解：CLIP 是双塔对比式；BLIP 在文本侧用 cross-attention 看图像，并加图文匹配/描述目标；BLIP-2 用可学习 query 的 Q-Former 压缩视觉信息；LLaVA 用 projector 把视觉特征映射成 LLM 的前缀 token；Qwen/InternVL 进一步引入动态分辨率、更强的视觉编码器和多任务数据。它们不是互斥的，现代 VLM 常组合多种结构。

## 5. 训练目标与推理流程

本课实验是 10 类分类，损失为交叉熵，优化器 AdamW、学习率 2e-3、weight_decay 1e-4、batch 64、15 epochs。`impl/results.md` 报告 44,618 个参数、最终 test_acc=0.3672、test_loss=1.6832。文本 prompt 对所有图像相同，因此文本分支主要提供一个固定的条件信号，模型真正学到的仍是视觉分类；它没有实现指令跟随，也没有生成式解码器。

真实 VLM 的训练通常分阶段：先用大规模图文对做对比/掩码/生成式预训练，得到视觉编码器和连接器；再用“图像 + 指令 $\to$ 回答”数据做视觉指令微调；最后可选地做偏好优化。推理时，分类模型取 argmax；生成式模型按 token 逐步采样或贪心解码，并受上下文长度、视觉 token 数和温度影响。评测要按任务选指标：VQA 看答案准确率，描述看文本相似度，检索看 Recall@K，定位看 IoU/mAP，OCR 看字符/文档级准确率，幻觉评测则检查回答是否被图像支持。

## 6. 关键设计取舍与常见误区

**早期融合 vs 晚期融合。** 早期融合让图文在每一层都交互，表达能力强，但序列更长、注意力成本更高，且需要大量图文对齐数据；晚期融合各自编码，计算便宜、模块可替换，但交互只发生在最后，细粒度对齐弱。交叉注意力和 projector 是中间路线：前者让文本按需查看图像，后者把视觉特征映射到 LLM 的输入空间。

**对比式 vs 生成式。** 对比式学的是“匹配分数”，擅长检索和零样本分类，不能直接回答问题；生成式能输出文本，但需要解码器，也更容易产生与图像不一致的幻觉。不能因为 CLIP 的检索分数高，就认为它具备生成式 VQA 能力。

**预训练、指令微调、RLHF 不是一回事。** 预训练解决“看见并对齐”，指令微调解决“按指令格式回答”，RLHF 解决“偏好和安全性”。如果指令微调数据里图像信息不足，模型可能学会用语言先验作答；如果评测集泄漏进预训练数据，分数会虚高。

**常见误区。** “VLM 就是 CLIP 加一个 LLM”过于简化，忽略了连接器、训练阶段和数据；“指令微调能教会模型新的视觉能力”通常不成立，它更多是教接口和任务格式；“RLHF 能消除幻觉”也没有保证；“模态类型 embedding”不是位置编码，它告诉模型 token 来自图像还是文本；“文本 prompt 固定”意味着本课模型没有真正的指令跟随。

## 7. 与本课机制实验的对应

`impl/core.py` 的 `PatchEmbed` 负责图像 token，`EarlyFusionVLM` 负责模态类型、拼接、位置编码、Transformer 和分类头；`impl/run.py` 的 `make_prompt`、`evaluate`、`main` 负责固定 prompt、评估和训练。`impl/results.md` 验证了：$32\times32$ 图像变成 64 个视觉 token；图像 token 与文本 token 能在同一序列中前向/反向；$[\mathrm{CLS}]$ 汇总后完成 10 类分类；最终准确率 36.72%，高于随机 10%。

课程 README 的机制实验是“画 VLM 谱系图：CLIP $\to$ BLIP $\to$ BLIP-2 $\to$ LLaVA $\to$ Qwen/InternVL，每个节点标注架构、训练目标、数据规模和代表任务，再挑两个节点写 150 字对比”。这不是 `core.py` 里的函数，需要单独完成；本课代码只验证了谱系中的一个教学节点（早期融合），不能替代谱系图。综述没有单一官方代码仓库，资产为空是预期行为。

可做的消融：去掉文本 token、去掉模态类型 embedding、去掉位置编码、改变 prompt、冻结图像编码器、增加 encoder 层数。观察准确率和训练稳定性，能帮助理解“文本分支到底贡献了什么”。注意本课结果低于同数据上的 ResNet/Swin，原因包括从零训练、只有一个 encoder layer、固定 prompt 和缺少预训练先验，不能据此判断早期融合路线本身优劣。

## 8. 自测与论文阅读提示

合上材料回答：1）对比式、掩码式、生成式 VLM 的训练目标分别是什么？2）图像-文本预训练、视觉指令微调和多模态 RLHF 的关系是什么？3）常见多模态评测集覆盖哪些能力？4）VLM 的主要局限有哪些：幻觉、数据泄漏、评测偏差、分辨率？5）把 CLIP、BLIP、LLaVA 放进同一条技术演进线，你能怎么讲？6）早期融合和 LLaVA 的 projector 有什么区别？

阅读综述（arXiv:2405.17247）时，先看范式分类和训练目标，再看数据、评测与局限，最后用“架构—目标—数据—任务”四列整理谱系。建议按 CLIP（arXiv:2103.00020）$\to$ BLIP（2201.12086）$\to$ BLIP-2（2301.12597）$\to$ LLaVA（2304.08485）$\to$ Qwen-VL（2308.12966）的顺序读原始论文，每篇只抓一个核心机制。读完后用 150 字比较两个节点，并说明你的比较依据是架构、训练目标还是数据规模。

## 原始论文

- **标题**：An Introduction to Vision-Language Modeling
- **作者**：Florian Bordes, Richard Yuanzhe Pang, Anurag Ajay, Alexander C. Li, Adrien Bardes 等（Meta 及合作机构）
- **发表**：arXiv preprint / 教程综述（2024）
- **arXiv**：[abs/2405.17247](https://arxiv.org/abs/2405.17247)
- **PDF**：[arxiv.org/pdf/2405.17247](https://arxiv.org/pdf/2405.17247)

## 官方资源

- 这个主题没有独立官方代码仓库；以原始论文、官方模型仓库和下面的课程资料为主。

## 学习仓库与补充资料

- [Hugging Face Computer Vision Course：Introduction to VLM](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/vlm-intro)
- [Awesome Multimodal Large Language Models（论文/模型清单）](https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models)

## 读完要能回答

1. 对比式、掩码式、生成式 VLM 的训练目标分别是什么？
2. 图像-文本预训练、视觉指令微调和多模态 RLHF 的关系是什么？
3. 常见多模态评测集覆盖了哪些能力？
4. VLM 的主要局限有哪些：幻觉、数据泄漏、评测偏差、分辨率？
5. 把 CLIP、BLIP、LLaVA 放进同一条技术演进线里，你能怎么讲？

## 机制实验（本地可跑）

用一页纸画一张 VLM 谱系图：CLIP → BLIP → BLIP-2 → LLaVA → Qwen/InternVL。每个节点标注架构、训练目标、数据规模和代表任务。最后挑两个节点写 150 字对比。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：43 · Swin Transformer](../../01-vision-backbones/43-swin-transformer/README.md) · [下一站：45 · Qwen-VL →](../45-qwen-vl/README.md)
