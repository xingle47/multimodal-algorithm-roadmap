# 32 · Janus

> G · 生成模型（选修）　｜　选修　｜　主论文：**Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation**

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

Janus 指出“理解”和“生成”对视觉表征的要求不同，因此解耦两条视觉编码路径，再交给共享 Transformer 处理。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Janus 处理“统一多模态理解与生成”的一个核心矛盾：理解任务需要语义、类别和全局信息，生成任务需要保留颜色、纹理、位置等细粒度细节；如果两种任务共用一个视觉 encoder，视觉表征可能互相牵制。Janus 的答案是解耦视觉编码：理解路径使用语义型 encoder（官方如 SigLIP），生成路径使用能还原图像的 tokenizer（官方如 VQ tokenizer），两路 token 再进入同一个共享 Transformer 联合建模；文本仍走自己的 tokenizer 和文本 token。本课要回答：为什么理解和生成可能需要不同视觉 encoder；共享 Transformer 如何处理两条路径；解耦视觉编码与统一序列建模是否矛盾；生成解码器如何还原图像；Janus-Pro 在数据和规模上改进了什么。机制实验用分类分支和重建分支验证双路编码、共享主干以及两路梯度通路。

## 2. 前置知识

需要 ViT/patch embedding、SigLIP 类语义编码器的直觉、VQ-VAE/向量量化、embedding 和 Transformer、自回归序列生成、分类交叉熵、MSE 重建、类型/位置 embedding。还要知道连续视觉特征与离散视觉 token 的区别：连续特征保留更多细节，离散 token 便于用语言模型式的自回归建模，但会引入量化误差。理解“共享 Transformer 参数”与“共享视觉 tokenizer/词表”不是同一件事。

## 3. 核心概念与公式

Janus 让同一张图像产生两路表示。本课的简化定义为：

$$
\begin{aligned}
u&=E_u(x)\in\mathbb{R}^{B\times64\times D}\quad(\text{理解路径语义 token}),\\
g&=E_g(x)\in\mathbb{R}^{B\times64\times D}\quad(\text{生成路径 token}).
\end{aligned}
$$

两路拼接后加类型和位置信息：

$$
S=[u,g]+\mathrm{type\_embedding}+\mathrm{pos\_embedding}\in\mathbb{R}^{B\times128\times D}
$$

共享 Transformer 对 $S$ 做标准的自注意力与 FFN，输出 $S'$。理解分支取前 64 个 token，做均值池化后接分类头：

$$
z_{\mathrm{cls}}=\mathrm{Linear}\big(\mathrm{mean}(S'[:, :64],\ \mathrm{dim}=1)\big)\in\mathbb{R}^{B\times10}
$$

生成分支取后 64 个 token，经过转置卷积解码器还原：

$$
\hat{x}=D_{\mathrm{gen}}(S'[:, 64:])\in\mathbb{R}^{B\times3\times32\times32}
$$

本课训练损失为

$$
L=\mathrm{CE}(z_{\mathrm{cls}},y)+\mathrm{MSE}(\hat{x},x)
$$

`type_embedding` 给两路 token 不同的类型标记，避免模型只靠位置猜分支；位置 embedding 让序列中每个 token 有顺序。共享 Transformer 让理解 token 和生成 token 在同一序列里互相注意，但两路 encoder 权重不共享，因此可以保留不同的视觉归纳偏置。本课的 generation branch 是连续图像重建，不是 Janus 官方的离散 VQ token 自回归生成；这是结构验证上的简化，不能用 MSE 评价真实图像生成质量。

官方 Janus 的核心是“decoupled visual encoding”：理解 encoder 负责给多模态理解提供语义特征，生成 encoder 负责把图像编码为适合重建/生成的视觉 token（如 VQ token）；文本、视觉理解 token、视觉生成 token 在同一 Transformer 中交互，但各自的 tokenizer/embedding 独立。理解训练通常是文本 token 的预测，生成训练是视觉 token 的自回归预测，共享 Transformer 参数同时被两条路径更新。解耦与统一并不矛盾：统一的是序列建模的主干和跨模态交互，不要求所有模态共享同一个 tokenizer。

## 4. 模型结构 / 算法流程与数据流

本课数据流：图像 $(B,3,32,32)$ 同时送入 `UnderstandingEncoder` 和 `GenerationEncoder`。前者用 `Conv2d(3→64, kernel=4, stride=4)` 得到 $(B,64,64)$ 的语义 token；后者用两层 stride-2 卷积（$32\to16\to8$，每层 BatchNorm + GELU）得到 $(B,64,64)$ 的生成 token。两路拼接后加 type/position embedding，得到 $(B,128,64)$，送入两层 `nn.TransformerEncoderLayer`。理解分支前 64 token 均值池化后接 `Linear(D,10)`，生成分支后 64 token 送入 `GenerationDecoder`：`ConvTranspose2d` 两次，$8\times8\to16\times16\to32\times32$，输出 $(B,3,32,32)$。官方 Janus 中，理解路径的语义 encoder、生成路径的 VQ tokenizer 和共享 Transformer 是分开的模块，生成时先自回归产生视觉 token，再由 VQ decoder 变成像素；理解时使用理解 encoder 的视觉 token 与文本 token 一起生成文本。

## 5. 训练目标与推理流程

本课设置 8 个 epoch、batch=64、AdamW lr=2e-3，联合优化分类交叉熵和重建 MSE。推理时直接前向得到分类 logits 和重建图；结果 `test_acc=0.3984`、`test_mse=0.0757`（图像做了标准化）。官方推理分为两类：理解时把图像经 understanding encoder 编码，与文本 prompt 一起输入共享 Transformer，自回归生成文本；生成时把提示文本送入共享 Transformer，自回归生成离散视觉 token，再经 VQ decoder 还原为图像。生成推理需要按 token 顺序解码，理解和生成共享主干但不共享视觉 tokenizer。

关键验证是梯度通路：`run.py` 在第一步分别计算分类损失和重建损失对共享 Transformer 参数的梯度，得到 `shared_cls=0.101504`、`shared_recon=0.016581`；理解 encoder 参数梯度范数 0.443567、生成 encoder 参数梯度范数 0.341467。这说明两条分支的损失都传到了共享参数，两个 encoder 也都参与了训练；仅看前向形状不够，必须做这种梯度检查，否则“共享 Transformer”可能只是拼接后由一条分支主导。

## 6. 关键设计取舍与常见误区

第一，为什么要解耦：理解需要语义抽象，生成需要像素级重建细节，一个 encoder 的中间特征很难同时最优；解耦让两边各自使用更合适的 tokenizer，而共享 Transformer 负责跨模态交互和任务适配。第二，解耦 vs 统一：共享主干保证了参数效率和跨模态迁移，但视觉 token 空间不同，模型需要 type embedding、投影层或 adapter 来对齐；这增加了参数和训练复杂度。第三，本课的 `GenerationEncoder` 是卷积 encoder，解码器是 transposed conv；官方生成路径通常是 VQ tokenizer（编码成离散码）加自回归模型（生成码）再加 VQ decoder。后者能做“生成”，本课的 MSE 重建只能说明信息可恢复，不能说明能采样新图像。第四，`type_embedding` 是必要的：否则拼接序列里同样位置的两路 token 难以区分，模型可能只学位置偏置。第五，共享 Transformer 同时被两种损失训练，可能出现梯度冲突或任务失衡；本课用损失相加，未做权重和调度消融，不能声称最优。第六，Janus-Pro 在数据和模型规模上的改进来自 README 的概述；这些改进不代表本课 toy 结果，也不能把 39.84% 分类准确率与论文性能比较。第七，MSE 对标准化图像是连续回归指标；真实生成图像的质量还需要分布、感知和条件保真度等评价，不能互相替代。

## 7. 与本课机制实验的对应

`UnderstandingEncoder`、`GenerationEncoder`、`GenerationDecoder` 和 `MiniJanus` 对应双路编码、共享 Transformer 与两支输出。`impl/results.md` 给出：模型 133,357 参数；输出形状 `u_tokens=(2,64,64)`、`g_tokens=(2,64,64)`、`merged=(2,128,64)`、`cls=(2,10)`、`recon=(2,3,32,32)`；梯度检查 `shared_cls=0.101504`、`shared_recon=0.016581`、`understanding_enc=0.443567`、`generation_enc=0.341467`；8 个 epoch 后 `test_acc=0.3984`、`test_mse=0.0757`。这些数字验证了：理解路径和生成路径各有 64 个 token，拼接成 128 个；分类和重建 loss 都对共享 Transformer 产生梯度；两个 encoder 也都收到梯度，解耦结构和梯度通路成立。与官方实现的差异见 `impl/README.md`：官方用真实理解 encoder（如 SigLIP）和生成 tokenizer（如 VQ）及大规模多模态训练，本课用两个小卷积 encoder 和重建 decoder 代替真实 tokenizer，共享 Transformer 仅 2 层 64 维，没有文本理解、指令生成和真实图像生成；这里的“生成”是连续 MSE 重建。

## 8. 自测与论文阅读提示

合上讲义回答 README 的五个问题：为什么理解和生成可能需要不同的视觉 encoder；Janus 的共享 Transformer 如何处理两条视觉路径；解耦视觉编码与统一 token 空间是否矛盾；生成解码器如何把离散视觉 token 还原成图像；Janus-Pro 在数据和模型规模上改进了什么。阅读《Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation》（arXiv:2410.13848），重点看双视觉 encoder 的结构、共享 Transformer 的输入组织、理解/生成两套训练目标，以及 Janus-Pro 的数据与规模实验；再对照 Show-o（共享主干、不同建模方式）和 Chameleon（纯自回归统一 token）比较设计取舍。自测时请能写出两路 token 的拼接方式和 type embedding 的作用，解释为什么不能把本课的 MSE 重建当作真实生成能力，并设计一个消融：如果两路共享同一个 encoder，分类准确率或重建 MSE 会怎样变化，为什么。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation
- 作者：Chengyue Wu, Xiaokang Chen, Zhiyu Wu, Yiyang Ma, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie, Xingkai Yu, Chong Ruan, Ping Luo
- 发表：CVPR 2025（2024）
- arXiv：<https://arxiv.org/abs/2410.13848>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

统一多模态理解与生成是通用多模态模型的重要目标，但两类任务对视觉表示的要求不同。多模态理解需要从图像中提取高维语义信息，例如物体类别、属性、关系和可被语言模型推理的概念，因此适合使用 SigLIP 这类语义编码器；视觉生成需要保留低层细节、空间结构、纹理和颜色，因此适合使用能把图像还原为离散码字的 VQ tokenizer。若理解与生成共享同一个视觉编码器或同一套视觉 token 空间，就可能出现“要语义还是要细节”的冲突：为理解优化的特征未必能还原图像，为重建优化的 VQ 码字又可能削弱语义。

现有方法大致分为两类：一类把理解模型和预训练扩散模型拼接起来（如 Emu、SEED-X 等），但生成并不由同一个 Transformer 承担；另一类用单个 Transformer 和一个视觉编码器同时做理解与生成（如 Chameleon、Show-o 等），但视觉表示往往要在两种任务间折中。Janus 要回答的是：能否让理解和生成各自使用最合适的视觉编码方式，同时仍完全共享一个自回归 Transformer 主干和一套语言建模目标？解耦是否会带来真正的收益，还是仅仅增加参数和训练复杂度？

### 2. 核心贡献

第一，论文提出 Janus 并首次明确强调统一多模态框架中“解耦视觉编码”的重要性：理解路径使用 SigLIP 语义编码器加适配器，生成路径使用 VQ tokenizer 的离散码字加适配器，两条路径的图像特征进入同一个 DeepSeek-LLM 1.3B 自回归 Transformer；文本、视觉理解 token 和视觉生成 token 在同一序列中由同一个模型处理。第二，模型没有为两种任务设计不同的注意力 mask 或分支结构：输入都被组织成 token 序列，模型用统一的 next-token 交叉熵训练，文本输出和图像码字输出都由自回归预测；生成路径额外使用一个随机初始化的图像预测头，输出视觉码字后再由 VQ 解码器还原图像。第三，设计三阶段训练：第一阶段冻结视觉编码器和 LLM，只训练理解适配器、生成适配器和图像头，使视觉与语言空间建立联系；第二阶段解冻 LLM，用纯文本、多模态理解和视觉生成数据做统一预训练；第三阶段用混合指令数据做监督微调，除生成编码器外全部更新。第四，通过系统的表示消融（Exp-A 至 Exp-F）证明解耦编码能缓解单一视觉编码器在理解与生成间的权衡；1.3B 的 Janus 在 MMBench、SEED-Bench、POPE 等理解基准上超过 LLaVA-v1.5-7B、Qwen-VL-Chat-7B 等更大模型，并在 COCO-30K FID 8.53、GenEval 61% 上展示生成能力。

### 3. 方法与结构

Janus 的整体流程是“三种输入各自编码，共享一个自回归 Transformer，再按 token 类型解码”。文本用 DeepSeek-LLM 自带 tokenizer 转为离散 ID 和词嵌入。图像输入时，理解任务把图像送入 SigLIP-Large-Patch16-384，得到高维语义特征，展平为序列后经两层 MLP 的 understanding adaptor 映射到 LLM 的输入维度。生成任务把图像送入一个 VQ tokenizer（码本大小 16,384），先把图像变成离散 ID 序列；训练时这些 ID 经码本嵌入和两层 MLP 的 generation adaptor 映射到 LLM 输入空间，作为生成条件的图像 token 或自回归目标；推理时由 LLM 输出图像 ID，再由 VQ 解码器还原为像素。所有图像在实验中被统一到 $384\times384$ 分辨率。

训练目标是统一的自回归交叉熵：

$$
L(\theta)=-\sum_i \log P_\theta(x_i\mid x_{<i}),
$$

其中 $x$ 可以是文本 token、表示理解图像的连续特征经适配器后的 token，或生成图像的离散码字。对理解和纯文本，模型使用 LLM 原有的文本预测头；对生成，模型使用一个随机初始化的图像预测头来预测码字。由于模型只做因果自回归，序列中每个 token 只能看前面的 token；论文强调 Janus 不需要针对任务特别设计注意力 mask。图像生成本质上是“先生成视觉码字序列，再解码成图像”；多模态理解则是“把图像语义特征与文本一起输入，再自回归生成文本回答”。

三条路径的输入表示在进入 Transformer 前被对齐到同一维度，但视觉编码器、适配器和输出头保持分离。这正是“解耦视觉编码、共享序列建模”的含义：统一的只是 Transformer 主干和序列建模接口，不是视觉 tokenizer。理解适配器负责把语义特征翻译成 LLM 能用的 token，生成适配器负责把 VQ 码字嵌入翻译成 LLM 输入；生成侧还需要图像头把隐藏状态映射回码本空间。论文指出，这种结构比只用一个视觉编码器多了一些投影参数，但让两个任务各自选择适合的编码器和表示。

数据与训练分三阶段。Stage I 只训练适配器和图像头，视觉编码器与 LLM 冻结，数据包括 1.25M ShareGPT4V 图像-文本描述（理解）和约 1.2M ImageNet-1K 样本（用类别名作为文本条件做视觉生成）。Stage II 解冻 LLM 做统一预训练，混合纯文本数据、多模态理解数据和视觉生成数据；视觉生成先在 ImageNet 类别条件数据上学习基本像素依赖，再加入开放域图文对，数据包含 WikiHow、WIT 等图文交错数据、图像描述、DeepSeek-VL 的表格/图表数据、多个图文对数据集以及 2M 内部数据。Stage III 做监督微调，数据包括纯文本对话、多模态指令数据、用于生成的部分图对数据和 4M 内部数据；微调时除生成编码器外全部更新，并只监督回答、遮掉系统与用户提示。论文报告整个训练耗时 7 天，使用 16 个节点、每个节点 8 张 A100（40GB）。

### 4. 数据、训练与实验设置

理解侧评估覆盖图像问答和视觉语言基准：VQAv2、GQA、POPE、MME、SEED-Bench、MMBench、MM-Vet、MMMU。生成侧使用 MSCOCO-30K FID、MJHQ-30K FID 和 GenEval 的组合生成准确率；其中 FID 衡量生成图像与真实图像分布的差异，GenEval 检查单体、双体、计数、颜色、位置和颜色属性等组合约束。对比对象包括：统一模型 Emu、NExT-GPT、SEED-X、Show-o、LWM、VILA-U；任务专用理解模型 LLaVA-v1.5-7B、Qwen-VL-Chat-7B 等；生成模型 DALL-E 2、SDXL、LlamaGen、PixArt-$\alpha$、Emu3-Gen、GigaGAN、Imagen、RAPHAEL 等。模型规模为 1.3B，视觉理解编码器 SigLIP-Large-Patch16-384，生成 tokenizer 码本 16,384，图像分辨率 384。

最重要的实验是视觉编码与训练任务的消融，六组设置分别为：A，理解与生成都用普通 VQ tokenizer 并联合训练；B，把 VQ 替换成用 SigLIP 蒸馏出的语义 tokenizer，联合训练；C，只保留语义 tokenizer 的理解训练，去掉生成；D，理解用 SigLIP、生成用 VQ（Janus 完整模型）；E，只用 SigLIP 做理解训练；F，只用 VQ 做生成训练。这组实验分别检验“单一 VQ 编码能否兼顾”“语义 tokenizer 是否更强”“去掉生成是否会改善理解”“解耦是否优于单编码器”和“统一训练是否损害某一任务”。此外，论文比较统一训练与纯理解/纯生成训练，并评估不同训练数据和模型规模下的生成效果。

### 5. 主要结果与证据

主结果方面，1.3B 的 Janus 在 MMBench、SEED-Bench、POPE 上分别达到 69.4、63.7、87.0，超过 LLaVA-v1.5-7B 和 Qwen-VL-Chat-7B 等更大模型；在 MMMU 上为 30.5。视觉生成方面，Janus 在 MSCOCO-30K 上 FID 为 8.53，在 GenEval 上为 61%，论文称其超过 DALL-E 2 和 SDXL 等生成模型。需要注意，FID 8.53 并非所有模型中的最低值：论文表中 PixArt-$\alpha$、Imagen、RAPHAEL 等专门生成模型仍有更低的 COCO FID，因此更稳妥的结论是“Janus 在统一模型中表现突出，并在部分生成基准上优于一些同规模或更大的模型”，而不是全面超过所有扩散生成器。

消融结果最能说明解耦的收益。Exp-A（VQ 同时用于理解与生成）的 POPE、MMBench、SEED、MMMU 分别为 60.1、35.0、34.9、24.7，COCO FID 为 8.72；Exp-D（SigLIP 理解加 VQ 生成）提升到 87.0、69.4、63.7、30.5，FID 降到 8.53，说明把理解端换成语义编码器并不牺牲生成，反而同时改善了两类指标。Exp-B（语义 tokenizer 同时用于理解与生成）为 82.4、52.7、54.9、26.6，FID 7.11，说明语义 tokenizer 的语义连贯码字能带来更好的生成 FID，但其理解仍明显低于 Exp-D；Exp-C 在 Exp-B 基础上只做理解训练，理解指标升到 83.9、62.1、60.8、27.5，表明让同一个编码器同时服务生成会拖累理解，生成训练与理解训练确实存在表示冲突。Exp-E（只用 SigLIP 做理解）为 85.9、70.6、64.8、28.8，与 Exp-D 接近，但 D 在 POPE 和 MMMU 上更高；Exp-F（只用 VQ 做生成）的 COCO FID 为 8.92，反而略差于统一训练的 Exp-D 的 8.53。综合这些证据，论文主张：解耦的关键收益在理解（尤其是用 SigLIP 而不是 VQ 作为理解编码器），统一训练则没有明显损害生成，也没有大幅拖累理解。

在生成质量的细分维度上，论文指出语义 tokenizer 在生成 FID 上有优势，部分原因可能是其离散码字更具语义连贯性，且其视觉编码器参数更多；而普通 VQ tokenizer 的码字更偏重建，生成端仍能工作。理解方面，使用 SigLIP 的模型相对 VQ 版本提升很大，说明语义表示对多模态问答、定位和推理类任务更关键。论文还通过定性样例展示 Janus 的文本到图像生成和更少幻觉的理解结果，但这些样例不足以替代大规模自动评测。

### 6. 局限与影响

第一，解耦视觉编码增加了模型组件：两个视觉编码器、两个适配器、图像预测头和 VQ 解码器；虽然共享 LLM 主干，但参数、显存和工程复杂度都高于单编码器方案，且需要精心设计三阶段训练和冻结/解冻策略。第二，生成依赖 VQ tokenizer：码本大小 16,384、离散量化误差和图像分辨率（$384\times384$）共同限制细节与保真度；生成码字序列较长，自回归解码也需要时间。第三，理解与生成的平衡并非自动达成：Exp-B 的 FID 7.11 优于 Exp-D 的 8.53，说明在生成上语义 tokenizer 可能比完整 Janus 更好；论文选择 SigLIP+VQ 是在理解、生成和灵活性之间的工程取舍，不能理解为“解耦在所有单项指标上都最优”。第四，训练数据包含大量自动改写、重描述和内部数据，阶段数据配比、图像筛选与指令混合会影响结果；统一训练的收益和负迁移仍会随任务与数据分布变化。第五，评测方面，理解基准中的 MMMU 仅 30.5，离更强的专用模型仍有差距；生成只覆盖图像，分辨率和评测（COCO/MJHQ FID、GenEval）不能完全代表开放域生成质量；没有视频、音频、3D 或交互式多轮生成。最后，视觉编码器参数和解码器引入的额外计算、训练所需的大规模数据以及生成内容的版权和滥用风险都是现实约束。

影响方面，Janus 把“理解和生成不必共享同一个视觉编码器”这一观点系统化，并用受控消融给出了证据。它和 Chameleon 的“全离散、统一视觉 tokenizer”路线、Show-o 的“共享离散视觉 token、自回归加离散扩散”路线形成对照；后续 Janus-Pro 在模型规模、数据和训练策略上进一步扩展（那是后续工作，不应把其规模与指标算作本文结果）。解耦视觉编码、双适配器、统一自回归主干的设计影响了后来的统一多模态模型；论文也提出可以扩展到点云、脑电、音频等模态，各自用独立编码器再用统一 Transformer 处理，不过本文没有实现这些扩展。

### 7. 阅读路线与思考题

建议先读第 3.1 节的架构图和第 3.2 节的三阶段训练，弄清楚“哪些模块冻结、哪些模块更新”以及理解/生成两路的 token 如何进入 LLM；再读第 3.3 节的统一交叉熵目标，确认图像码字和文本 token 的预测共享同一个自回归分解。随后精读第 4.5 节的 Exp-A 至 Exp-F 和表 5，把每一行与“视觉编码器、是否联合训练”两个变量对应起来，区分理解收益与生成收益。最后看第 4.3 节评测设置和第 4.4 节结果，把理解基准与 COCO/MJHQ FID、GenEval 分开解读。可以对照 Chameleon（单 VQ、全自回归）、Show-o（统一离散 token、图像掩码扩散）和 Emu（外接扩散模型）三种路线，思考统一粒度、编码器共享和生成建模方式之间的关系；也可继续读 Janus-Pro 了解后续在数据和规模上的扩展，但要注意两者不是同一篇论文。课程 README 的“扩展论文”和“官方资源”中有官方实现与更多资料可对照。

思考题：为什么 SigLIP 语义特征适合理解、VQ tokenizer 适合生成？请分别写出两路特征进入 LLM 前的映射，并说明生成时图像 token 如何从码字变成像素。Janus 没有专门的注意力 mask，那么它如何区分理解 token、生成 token 与文本 token？三阶段训练中如果 Stage I 不冻结 LLM 会发生什么？Exp-B 的 FID 比 Exp-D 更好，为什么作者仍选择 D？请解释 Exp-B 与 Exp-C 的差异，并判断“解耦编码是否必然提高生成质量”。如果去掉生成编码器、只保留 SigLIP，理解和生成各会损失什么？课程 `impl/` 中双卷积编码器、分类头加 MSE 重建的最小实现只验证双路编码与共享主干存在梯度通路，并不是 VQ 码字生成或真实图文对话，不能把它当作 Janus 的能力或指标。

## 官方资源

- [官方代码（deepseek-ai/Janus）](https://github.com/deepseek-ai/Janus)
- [官方权重（Janus-1.3B）](https://huggingface.co/deepseek-ai/Janus-1.3B)
- [官方权重（Janus-Pro-1B）](https://huggingface.co/deepseek-ai/Janus-Pro-1B)

## 学习仓库与补充资料

- [Janus 官方仓库](https://github.com/deepseek-ai/Janus)
- [Janus-1.3B 模型卡](https://huggingface.co/deepseek-ai/Janus-1.3B)

## 读完要能回答

1. 为什么理解和生成可能需要不同的视觉编码器？
2. Janus 的共享 Transformer 如何处理两条视觉输入路径？
3. 解耦视觉编码与统一 token 空间矛盾吗？
4. 生成解码器如何把离散视觉 token 还原成图像？
5. Janus-Pro 在数据和模型规模上改进了什么？

## 机制实验（本地可跑）

实现解耦视觉编码器：同一张 CIFAR-10 图像分别经过 understanding encoder 和 generation encoder，把两路 token 拼进共享 Transformer，验证两路梯度和输出 shape。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：31 · Show-o](../31-show-o/README.md) · [下一站：33 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec →](../../02-audio/33-speech-recognition/README.md)
