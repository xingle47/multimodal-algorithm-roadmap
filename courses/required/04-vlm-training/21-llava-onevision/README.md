# 21 · LLaVA-OneVision

> M2 · VLM 架构与训练　｜　必修　｜　主论文：**LLaVA-OneVision: Easy Visual Task Transfer**

> **提示**：LLaVA-OneVision 的训练管线在 LLaVA-NeXT 仓库中已标记为 legacy；新训练管线可继续关注 LMMs-Engine。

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

LLaVA-OneVision 用一个模型统一单图、多图和视频任务，重点看 AnyRes 输入、视觉 token 组织和跨任务迁移。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

图片的长宽比千差万别：发票、网页截图、表格、文档、海报都是窄长或扁平的，而多数视觉编码器要求固定方形输入。如果一律把图缩到 224×224 或 336×336，小字和细节就会糊掉；如果简单提高分辨率，又会让视觉 token 数暴增、语言模型上下文爆炸。LLaVA-OneVision 的 AnyRes 思路是：按长宽比把高分辨率图切成若干网格子图，每个子图分别编码，同时保留一张全局缩略图提供整体上下文，最后把子图和缩略图的视觉 token 拼成一条序列。这样既保留局部细节，又控制 token 预算。本课用 32×32 的 CIFAR 图实现 AnyRes 的切分、缩略图拼接和 token 形状检查：实现 `AnyResTiler`、共享的 `PatchEmbed`、`MiniLLaVAOneVision`，观察不同网格下的 crop 数与视觉 token 数。学完要能回答：AnyRes 如何为不同长宽比选择网格；子图 token 与全局缩略图 token 如何拼接；同一个模型如何服务单图、多图和视频；视觉 token 预算在任务之间如何分配；OneVision 的迁移实验说明了什么。

## 2. 前置知识

需要理解 ViT 的 patch 化、卷积、token/embedding、自注意力与 Transformer、位置编码、`[CLS]` 读出和分类头。还要能看懂 `torch.chunk` 沿某个维度切分张量、`F.interpolate` 做双线性缩放、`reshape` 与 `view` 的维度变化。最好知道 LLaVA 系列的基本结构：视觉编码器 → projector → 语言模型，图像 token 与文本 token 拼成一条序列。17、18 课讨论过“视觉 token 数影响序列长度和计算”，本课把它推进到“不同长宽比如何分配视觉 token”。视频/多图在本课不实际训练，但理解“一张图是一段可变长 token 序列”后，多图就是把多段这样的序列依次拼接，视频则是按帧或采样片段重复这个过程。

## 3. 核心概念与公式

记图像 $I\in\mathbb{R}^{3\times H\times W}$，宽高比 $a=W/H$。候选网格集合为 $\{(r,c)\}$，其中 $r$ 是行数、$c$ 是列数。选择规则是：先让网格宽高比 $c/r$ 尽量接近 $a$，比例相同时优先选择 tile 更多的网格。可写成

$$
\text{grid}^* = \operatorname*{argmin}_{(r,c)}\left(|c/r-a|,\; -(r\cdot c)\right)
$$

选定网格后，图像沿高度切成 $r$ 份、沿宽度切成 $c$ 份，得到 $T=r\cdot c$ 个子图，第 $(i,j)$ 个子图形状为 $(3,H/r,W/c)$。另外把整张图用双线性插值缩放到子图大小，作为 1 张全局缩略图。于是 crop 数 $M=T+1$，堆叠后形状为 $(B,M,3,h,w)$，其中 $h=H/r$、$w=W/c$。所有 crop 共享同一个 patch 编码器；若 patch 大小为 $p$，则每个 crop 产生 $(h/p)\cdot(w/p)$ 个视觉 token，总视觉 token 数为

$$
N_{\text{vis}} = M\cdot\frac{h}{p}\cdot\frac{w}{p} = (T+1)\cdot\frac{H}{r}\cdot\frac{W}{c}\cdot\frac{1}{p^2}
$$

这个式子揭示了本课一个反直觉现象：在 32×32 的小图实验中，网格从 $(1,1)$ 变成 $(2,2)$ 时，每个 crop 变小，单 crop token 从 $8\times8=64$ 降到 $4\times4=16$，所以总 token 反而从 128 降到 80。真实的 LLaVA-OneVision 会把每个 tile 编码到固定的高分辨率尺度，这时 tile 越多，总 token 通常越多；本课为了在 32×32 上做小实验，缩略图也被缩放到当前 tile 大小，因此 token 数随网格增多而下降。理解公式后就能分清“网格数”与“token 预算”不是简单的单调关系，取决于编码器的输入分辨率和共享权重。

## 4. 模型结构 / 算法流程与数据流

`AnyResTiler.choose_grid(H,W)` 计算 $\text{aspect}=W/H$，用 `min` 在候选中按 `(|c/r - aspect|, -(r*c))` 选择；$(2,2)$ 与 $(1,1)$ 在方形图上的比例为 1，但 $(2,2)$ 的 tile 更多，所以方形 32×32 自动选中 $(2,2)$。`forward` 用 `torch.chunk` 先沿行、再沿列切分，把子图 `stack` 成 $(B,T,3,h,w)$，再用 `F.interpolate` 生成整图缩略图并拼在子图后面，得到 $(B,T+1,3,h,w)$。`PatchEmbed` 是共享的 `Conv2d(3,64,kernel_size=4,stride=4)`，输入被 reshape 成 $(B\cdot M,3,h,w)$ 后编码，输出 $(B\cdot M,N,64)$，再 view 回 $(B,M\cdot N,64)$ 并把 tile 与 thumbnail 的顺序展平成一条视觉序列。`MiniLLaVAOneVision` 过 `projector`（Linear(64,64)），加一个可学习 [CLS]，加位置编码（预分配 $1+(\text{max\_tiles}+1)\cdot64$ 个位置，覆盖最大候选网格），再经过 2 层 pre-norm Transformer，最后取 [CLS] 经 LayerNorm 和 `Linear(64,10)` 做 CIFAR 十分类。run.py 打印各候选网格的 crop 数、视觉 token 数和实际 projector 输入 shape。

## 5. 训练目标与推理流程

本课是分类任务，目标是交叉熵。数据 2048 训练/512 测试，batch=64，8 个 epoch，AdamW，学习率 2e-3。推理时先自动选网格、切 tile 与缩略图，再编码、投影、拼接、送入 Transformer，取 [CLS] logits 做 argmax。results.md 显示：网格 $(1,1)$ 有 2 个 crop（1 个 tile + 1 个缩略图）、128 个视觉 token；$(1,2)$ 与 $(2,1)$ 各有 3 个 crop、96 个 token；$(2,2)$ 有 5 个 crop、80 个 token；自动选择为 $(2,2)$，projector 输入 shape 为 $(2,80,64)$，最终 test_acc=0.3496，参数量 95,626。这里可以看到 AnyRes 的完整链路：先决定网格，再切分，再加全局缩略图，再共享编码、投影和拼接。推理阶段只需要前向，不需要生成文本；真实 OneVision 则以自回归方式生成回答，视觉 token 作为 prompt 的一部分。统一单图、多图、视频的关键在于：模型不依赖固定数量的图像输入，而是接受可变的视觉 token 序列；多图和视频只是把多段视觉 token 与文本 token 交替拼接，并用训练时见过的 token 预算控制长度。

## 6. 关键设计取舍与常见误区

第一，网格选择要兼顾长宽比与 token 预算：比例更接近能减少切分畸变，tile 更多能保留细节，但代价是更多 token 和算力。第二，子图与缩略图缺一不可：子图看细节，缩略图看全局；只有子图会让模型失去整体结构，只有缩略图会丢失小字和局部细节。第三，所有 crop 共享同一个视觉编码器，既省参数又能保持尺度一致；共享也意味着编码器要在不同尺度上表现稳定，真实系统通常固定 tile 的输入分辨率。第四，位置编码长度要留出余量，否则候选网格变大时 token 会被截断；本课以最大 tile 数预分配位置，是工程上常见做法。第五，视觉 token 预算要在任务间分配：文档/OCR 需要更多 token，自然图像问答可能少一些；多图和视频更要限制每张图或每帧的 token 数。第六，本课的 token 数随网格增多而减少，是因为小图与缩略图被缩放到 tile 大小；不要把这个 toy 现象当成真实 OneVision 的结论，真实模型通常 tile 越多 token 越多。第七，高分辨率与 OCR/文档理解强相关，但不能只看分辨率，还要看视觉编码器训练时的分辨率和语言模型的上下文长度。

## 7. 与本课机制实验的对应

`impl/core.py` 中，`AnyResTiler` 负责网格选择与切分，`PatchEmbed` 负责共享 patch 编码，`MiniLLaVAOneVision` 负责投影、拼接、位置编码与分类；`token_count` 返回 crop 数与视觉 token 数。`impl/run.py` 先枚举候选网格打印 token 数，再自动选网格并打印 projector 输入 shape，最后训练 8 个 epoch 报告 test_acc；`impl/results.md` 给出 128、96、96、80 的 token 数、$\text{auto\_grid}=(2,2)$、$\text{projector\_input}=(2,80,64)$ 和 test_acc=0.3496。这与 README 的机制实验目标完全对应：观察多尺度/网格切分与全局缩略图拼接，检查 token 数变化和 projector 输入 shape。一个值得保存的“反直觉样例”就是网格从 $(1,1)$ 到 $(2,2)$ 时 token 数下降，解释见第 3 节公式；另一个观察是最终准确率 34.96%，只比 17、18 课的 31–34% 略高，说明这种简化模型并没有从根本上解决视觉理解，只是验证了数据流。扩展时可把候选网格加入 $(1,3)$、$(3,1)$ 等，观察长宽比更大的图像如何分配 token。

## 8. 自测与论文阅读提示

合上讲义回答 README 的五个问题，并手算：给定一张 100×300 的图，候选网格为 $(1,1)$、$(1,2)$、$(2,1)$、$(2,2)$，哪个网格比例最接近、token 数如何计算。然后读 LLaVA-OneVision: Easy Visual Task Transfer（arXiv:2408.03326），重点看 AnyRes 的网格选择、视觉 token 如何组织、单图/多图/视频的统一方式以及跨任务迁移实验；注意区分论文里的真实配置与本课的小实验。也可对照官方仓库 LLaVA-VL/LLaVA-NeXT 中的视觉预处理代码。建议自测时能解释：为什么需要缩略图；为什么共享 patch 编码器；多图与视频如何复用同一套 token 序列接口；如果把 patch 大小改为 8，token 数如何变化；为什么本课的 token 数随 tile 数增加而减少而真实模型通常相反。最后思考 token 预算的工程问题：在固定上下文长度下，如何为单图、多图、视频分配视觉 token，并在文档理解与自然图像问答之间权衡。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：LLaVA-OneVision: Easy Visual Task Transfer
- 作者：Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Yanwei Li, Ziwei Liu, Chunyuan Li
- 发表：arXiv 2024 / 技术报告（2024）
- arXiv：<https://arxiv.org/abs/2408.03326>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

多模态模型需要同时处理单图问答、多图比较与推理、以及视频理解。此前很多模型按场景分别设计：单图模型针对 VQA、OCR 和图表优化；多图和视频模型则另起炉灶，用专门的数据和架构。结果是数据和模型碎片化，而且“单图训练的能力能否迁移到多图与视频”缺少系统证据。与此同时，图像长宽比差异巨大，把一张网页截图或发票统一缩到方形会丢掉小字，而直接提高分辨率又会让视觉 token 数爆炸、超过语言模型的上下文。

这篇技术报告提出的问题是：能否用一个模型统一支持单图、多图和视频，并让单图能力“迁移”到后两者？如何用简单的训练阶段设计实现这种迁移？视觉 token 如何按长宽比与预算分配？它给出 LLaVA-OneVision 系列（0.5B、7B、72B 三个规模），并强调“Easy Visual Task Transfer”这一训练设计。

### 2. 核心贡献

第一，提出 LLaVA-OneVision 统一模型，用同一个架构和训练配方服务单图、多图和视频三类任务，并在各自主流 benchmark 上取得有竞争力的结果。第二，提出一个简单的三阶段训练流程：视觉—语言对齐（只训练连接器）、高质量单图指令微调、任务迁移（从单图迁移到多图与视频），并观察到单图的强能力可以有效地迁移到多图与视频。第三，构建 LLaVA-OneVision-Data 单图指令数据集，规模约 320 万条问答，数据来自现有公开数据集并经过答案重写与筛选，覆盖 VQA、OCR、文档、图表、数学与知识等。第四，采用 AnyRes 切块与全局缩略图方案，把不同长宽比的图像编码为受预算约束的视觉 token（论文中每张图最多约 729 个视觉 token），支撑高分辨率的 OCR 与文档理解。第五，系统报告了三个规模模型在单图、多图、视频 benchmark 上的结果，为该系列后续工作提供了基线。

### 3. 方法与结构

视觉端使用 SigLIP 视觉编码器（384 分辨率），先按图像长宽比决定切块网格。设图像宽高比为 $a=W/H$，候选网格为 $(r,c)$，按比例接近度与块数选择：

$$
\text{grid}^{*}=\operatorname*{argmin}_{(r,c)}\left(\left|\frac{c}{r}-a\right|,\;-(r\cdot c)\right)
$$

选定网格后，把图像切成 $r\times c$ 个子图，每个子图分别编码；另外把整张图缩放成一张缩略图作为全局上下文。所有子图与缩略图共享同一个视觉编码器，token 数受上限约束（每图约 729 个），得到视觉 token 序列 $V$，再经两层 MLP 连接器投影到语言模型维度：

$$
H=P(V)\in\mathbb{R}^{N\times d_l}
$$

随后把 $H$ 与文本 token 嵌入 $E_T$ 拼接为 $[H;E_T]$，加入位置信息并送入语言模型（Qwen-2 系列），用下一个 token 的交叉熵训练：

$$
\mathcal{L}=-\sum_{t}\log p_\theta(y_t\mid H, y_{<t})
$$

训练阶段是核心机制。阶段一“对齐”：冻结视觉编码器与语言模型，只训练连接器，让视觉表征映射到语言模型的表示空间。阶段二“高质量知识学习”：解冻并训练全部参数，在 LLaVA-OneVision-Data 上做单图指令微调，这一阶段决定了单图能力的上限。阶段三“任务迁移”：在包括多图与视频的数据上继续微调，让模型学会处理多段视觉 token 的拼接与比较；作者的关键观察是，只要阶段二打好了单图基础，阶段三并不需要额外的大规模单图数据，迁移后单图能力也不会明显下降。

多图与视频共用同一套序列接口：多张图就是把多组视觉 token 依次拼接，文本在组间穿插；视频则按帧或片段重复该过程，形成更长的多模态序列。模型不依赖固定数量的图像输入，而是接受可变长度的视觉 token 序列。

### 4. 数据、训练与实验设置

训练数据包括：约 55.8 万条对齐数据（LCS-558K，用于阶段一的连接器对齐）；约 320 万条单图指令数据 LLaVA-OneVision-Data，覆盖 VQA、OCR、文档、图表、数学与知识等类型，由公开数据集的问答经重写、筛选和去重得到；以及多图与视频指令数据（来自公开数据集与视频采样片段），用于阶段三的迁移训练。论文对数据来源、过滤和混合做了较多说明，强调单图数据质量是后续迁移的基础。

训练分三阶段进行，采用 AdamW 与余弦学习率，阶段一学习率较高、只训练连接器；阶段二、三解冻全部参数、学习率较低。模型规模为 0.5B、7B、72B，语言骨干为 Qwen-2 系列，视觉编码器为 SigLIP-384，单图视觉 token 预算约 729。

评测按任务分三组：单图 benchmark 包括 MMMU、MathVista、DocVQA、ChartQA、TextVQA、AI2D、MMBench、SEED、MME、VQAv2 等；多图 benchmark 包括 Mantis、BLINK、MuirBench 等；视频 benchmark 包括 MVBench、VideoMME、ActivityNet-QA、EgoSchema 等。对照模型包括同期的开源多模态模型（如 LLaVA-NeXT、Qwen-VL 系列、InternVL 系列）与闭源模型（如 GPT-4V、Gemini），比较在一致的评测协议和答案抽取下进行。消融主要围绕训练阶段顺序、数据混合以及 AnyRes 的 token 预算。

### 5. 主要结果与证据

单图能力方面，论文报告 LLaVA-OneVision 7B 在多个单图 benchmark 上超过此前的开源模型 LLaVA-NeXT，并在文档、图表、OCR、数学等任务上达到有竞争力的水平；72B 版本在部分任务上接近或超过更强的闭源模型（具体分数以论文表格为准）。这一阶段的结论是：高质量的单图指令数据与训练配方是模型能力的基石。

迁移能力方面，阶段三只在多图与视频数据上继续训练，却同时保持了单图能力，并在多图比较、视觉推理与视频理解 benchmark 上取得当时开源模型中领先或接近领先的结果；7B 版本在多图与视频任务上超过同期不少更大模型。这支持了论文的核心假说：单图上学到的视觉—语言能力可以迁移到多图与视频，而不必为每种模态重新设计架构或重新收集大规模单图数据。

消融与对照表明：三阶段顺序是有效的，跳过或调换阶段会损害迁移效果；AnyRes 切块与全局缩略图结合，能显著改善长宽比大、包含小字或细节的图像（文档、截图、图表）的表现；视觉 token 预算在 729 附近是可接受的折中，继续增加会抬高上下文与计算开销。0.5B 小模型在部分任务上也能超过更大的旧模型，说明数据与配方的重要性不亚于参数规模。

### 6. 局限与影响

局限方面：这是一篇技术报告，训练数据中大量答案由强模型重写生成，可能继承其偏差、错误与风格，也可能与评测集存在分布重叠，泄漏风险需要用去重与对照来检查；评测以公开 benchmark 为主，开放式生成、幻觉、安全与长视频的覆盖有限；AnyRes 依赖固定 token 预算，极端长宽比与超长视频仍会受上下文长度限制；72B 模型的推理成本很高。视频方面主要以采样帧和公开短视频集为主，对长视频时序推理的结论需要谨慎外推。

影响方面：LLaVA-OneVision 成为开源统一 VLM 的重要样板，其“三阶段、从单图迁移到多图/视频”的训练范式被后续工作广泛参考；LLaVA-OneVision-Data 与 AnyRes 的 token 预算设计也被后续模型使用。它把“视觉任务迁移”作为一个明确议题，促使社区思考如何用统一的数据与训练流程、而不是为每种视觉模态单独造模型，也为后来的统一多模态模型提供了基线。

### 7. 阅读路线与思考题

建议阅读顺序：先读导言中提出的统一目标与迁移假说，再重点读方法部分的 AnyRes 网格选择、三个阶段的数据与训练设计，随后读单图、多图、视频三组结果表，最后看消融与数据构成。读的时候注意区分“论文报告的经验结论”和“你所在任务上的可迁移性”。

思考题：为什么单图能力可以迁移到多图与视频？三个阶段各自解决什么问题，能不能合并或省略？AnyRes 的网格与预算如何影响长宽比大的图像？为什么缩略图不可少？多图和视频在 token 序列上如何组织，计算量如何随图像数增加？如果只重做单图数据，是否能维持多图与视频性能？训练数据由模型生成会带来哪些风险，应如何检测泄漏？

## 官方资源

- [官方代码（LLaVA-VL/LLaVA-NeXT）](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [官方项目页](https://llava-onevision.lmms-lab.com/)
- [官方权重（0.5B）](https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov)
- [官方权重（7B）](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov)

## 学习仓库与补充资料

- [LLaVA-NeXT 官方仓库](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [0.5B 模型卡](https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov)

## 读完要能回答

1. AnyRes 如何把不同长宽比的图像切成多个子图？
2. 子图 token 与全局缩略图 token 如何拼接？
3. 同一个模型如何服务单图、多图和视频？
4. 视觉 token 预算在任务之间如何分配？
5. OneVision 的迁移实验说明了什么？

## 机制实验（本地可跑）

实现 AnyRes：对 CIFAR-10 图像做多尺度/网格切分与全局缩略图拼接，检查 token 数变化和 projector 输入 shape。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：20 · What Matters When Building VLMs](../20-what-matters-vlm/README.md) · [下一站：22 · 多模态数据工程：过滤、去重、配比与许可 →](../../05-data-eval-align-safety/22-multimodal-data/README.md)
