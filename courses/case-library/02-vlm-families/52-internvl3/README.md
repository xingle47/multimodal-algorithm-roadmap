# 52 · InternVL3

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models**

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

InternVL3 重点在“原生多模态预训练”和训练/测试配方，适合研究如何把图文混合训练流程做得更干净。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

InternVL3 把重点放在“原生多模态预训练”和训练/测试配方。一个核心工程问题是：不同分辨率的图像会产生不同数量的 patch token；若位置编码依赖固定长度的可学习位置表，模型就很难在多种网格尺寸间复用。V2PE（Variable Visual Position Encoding）讨论的是让位置编码适应可变位置间隔。本课用一个简化的归一化连续 2D 正弦位置编码，让同一个模型同时处理 $32\times32$（$8\times8=64$ 个 patch token）和 $16\times16$（$4\times4=16$ 个）输入。

读完要能回答：native multimodal pretraining 与“先训 LLM 再接入视觉”有何差别；V2PE 有什么作用；图文混合训练如何处理不同任务的 loss 与模板；test-time scaling 对结果的影响；InternVL3 与 2.5 最关键的变化。本课只实现 V2PE 这一项，不实现混合训练、MPO、test-time scaling。

## 2. 前置知识

ViT 的 patch embedding、序列长度与分辨率的关系；Transformer encoder 的自注意力、FFN、LayerNorm、pre-norm；正弦位置编码；归一化坐标；图像插值；PyTorch 的 $(B,N,D)$ 形状；复杂度 $\mathcal{O}(N^2D)$。先明确：patch token 数 $N=(H/p)\cdot(W/p)$，$p$ 是 patch 边长；若 $p=4$，$32\times32$ 得 $8\times8=64$，$16\times16$ 得 $4\times4=16$。图像像素多四倍，token 多四倍，而注意力计算量约多十六倍。

## 3. 核心概念与公式

PatchEmbed 用 $\mathrm{Conv2d}(3,D,\mathrm{kernel}=4,\mathrm{stride}=4)$，无 padding，输出 $(B,D,H/4,W/4)$，flatten+transpose 得 $(B,N,D)$。固定位置表 $\mathrm{nn.Embedding}(M,D)$ 需要预先指定最大长度 $M$；多分辨率时 $N$ 变化，要么插值位置表，要么换位置编码。

本课 V2PE 的具体做法：对 $H_p\times W_p$ 网格生成归一化行列坐标 $y_i=i/(H_p-1)$、$x_j=j/(W_p-1)$，范围 $[0,1]$（$H_p=1$ 时取 $0$；代码直接用 linspace，故此处讨论常规 $H_p>1$）。设 $d$ 为隐藏维，$d$ 需被 4 整除：每个轴占 $\mathrm{half}=d/2$ 维，每个轴用 $\mathrm{half}/2$ 组频率。频率 $\omega_k=10000^{-2k/\mathrm{half}}$，$k=0,1,\dots,\mathrm{half}/2-1$（代码以 arange(0,half,2) 生成）。编码为：$y$ 轴每个频率放一对 $[\sin(y_i\cdot\omega_k\cdot s),\cos(y_i\cdot\omega_k\cdot s)]$，$x$ 轴同理；最后把 $y_{\text{pe}}$ 与 $x_{\text{pe}}$ 拼接得 $(1,N,D)$。$s$ 是标量可学习参数 $\mathrm{pos\_scale}$，初值 1，用来学习位置间隔的缩放。

为什么不固定位置表就能适配？正弦编码是位置的函数，$N$ 变化时按新网格在线计算即可，不需要改变参数。为什么叫“variable interval”？归一化后所有分辨率都落在 $[0,1]$，但相邻 token 的坐标间隔是 $1/(H_p-1)$ 或 $1/(W_p-1)$，随分辨率变化；同一模型因此看到不同的实际间隔。官方 V2PE 在 LLM 的位置编码层使用可变位置间隔；本课在视觉编码器入口用简化 2D 正弦实现类比，不能等同。

## 4. 模型结构 / 算法流程与数据流

MiniInternVL3：$\mathrm{PatchEmbed}(4\times4,\mathrm{stride}=4)$ $\to$ 加位置编码 $\to$ 2 个 $\mathrm{TransformerEncoderLayer}(\mathrm{d\_model}=64,\mathrm{nhead}=4,\mathrm{dim\_feedforward}=128,\mathrm{dropout}=0.1,\mathrm{GELU},\mathrm{norm\_first}=\mathrm{True})$ $\to$ 对 token 求平均 $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(64,10)$。输入 $32\times32$ 时 token 为 $(B,64,64)$，输入 $16\times16$ 时为 $(B,16,64)$；位置编码分别为 $(1,64,64)$ 与 $(1,16,64)$，相加时广播到 batch。Transformer 的 $q/k/v$ 形状都是 $(B,N,64)$，注意力矩阵是 $(B,4,N,N)$；$N$ 越大，空间与计算越大。

`core.py` 的 Variable2DPosition 在 forward 中从 $H,W$ 动态计算位置，$\mathrm{pos\_scale}$ 作为参数参与梯度；PatchEmbed 不依赖固定分辨率。`run.py` 将 $32\times32$ 标准化图像用双线性插值下采样到 $16\times16$，得到 train16/test16；每个 epoch 依次在 train32 和 train16 上训练，然后在两个测试集上分别评估，因此同一套参数同时学习两个分辨率。

## 5. 训练目标与推理流程

本课是分类：两个分辨率都用交叉熵损失，标签共享。训练 10 个 epoch，AdamW，lr=2e-3，weight_decay=1e-4，batch=64，图像先按训练集统计量标准化，$16\times16$ 由 $32\times32$ 插值得到。模型共 70,859 参数。结果（本地 results.md）：acc32=0.4004，acc16=0.3828；最终 test_loss32=1.6510、test_loss16=1.7088，耗时 18.44s。

推理时给定任意 $H\times W$ 图像，先算 $H_p=H/4$、$W_p=W/4$，生成对应位置编码后前向即可；例如 $64\times64$ 图像会有 $16\times16=256$ 个 token（本课模型未训练该分辨率，只能说明形状可生成）。真实 InternVL3 的训练还会混合图文数据、不同任务模板与 loss 权重，并做 test-time scaling；其原生多模态预训练是把图像与文本在同一预训练流程中联合建模，而不是等 LLM 训完再嫁接视觉，这样做能让视觉表示更早进入语言建模目标，但对数据配比、训练稳定性与算力提出了更高要求。

## 6. 关键设计取舍与常见误区

第一，固定长度位置表不是不能用，而是需要插值或截断、并且要和 $N$ 绑定；正弦/连续坐标更容易扩展到新分辨率，但归一化会压缩区别：同一坐标范围下，高分辨率相邻 token 的间隔更小，模型仍需从数据中学习这种尺度变化。可学习的 $\mathrm{pos\_scale}$ 就是给模型一个调节旋钮。

第二，V2PE 不是“不要位置编码”。注意力对顺序不敏感，去掉位置编码会丢失空间结构；V2PE 改变的是位置的表示方式和间隔，而不是取消位置信息。把本课的视觉侧简化实现说成论文完整机制，是常见夸大。

第三，native multimodal pretraining 不只是“把视觉编码器和 LLM 一起训练”这么简单；它涉及数据混合比例、任务模板、训练阶段与目标设计。本课不实现这些，不能用它判断原生预训练与后接视觉的优劣。

第四，test-time scaling 并不改变模型参数，而是推理阶段增加采样/验证等计算；它会提升某些可验证任务的表现，但也增加延迟，且不能替代训练数据与模型能力。

第五，高分辨率不是免费的：分辨率翻倍，token 数按平方增长，注意力的计算和显存也随之增长；V2PE 只解决位置编码的适配，不解决成本。

## 7. 与本课机制实验的对应

函数对应：PatchEmbed 把图像切成 token；Variable2DPosition 根据网格 $H,W$ 生成归一化 2D 正弦位置并用 $\mathrm{pos\_scale}$ 缩放；MiniInternVL3.forward 计算网格尺寸、加位置、过 Transformer、平均池化、分类。`run.py` 的 train_epoch/evaluate 计算 loss/准确率，main 构造 train32/train16 与对应测试集，共用一个模型。

结果（本地 results.md）：params=70,859；acc32=0.4004、acc16=0.3828；最终 loss32=1.6510、loss16=1.7088。可做消融：把 Variable2DPosition 换成固定 nn.Embedding，检查 $16\times16$ 输入是否会因位置表/长度处理失效；去掉 $\mathrm{pos\_scale}$ 或固定为 1；加入 $64\times64$ 输入观察 token 数与显存；比较只训练单一分辨率与混合训练的差异。

## 8. 自测与论文阅读提示

自测：1）为什么固定长度位置表不适合多分辨率？2）归一化坐标如何改变位置间隔？3）正弦位置编码为什么可以处理任意长度？4）V2PE 在 LLM 侧与视觉侧可能有什么区别？5）$64\times64$ 输入会生成多少 token？6）原生多模态预训练与后训练阶段再接视觉有什么不同？

阅读论文时先看摘要与引言，明确 native multimodal pretraining、V2PE、混合训练与 test-time scaling 四块；再读 V2PE 的动机、公式与位置分配，注意位置编码是在 LLM 的哪个层、如何区分视觉与文本 token；最后看数据/训练配方与评测。论文的具体数值请核对原文，本课只做机制对照。论文页面：https://arxiv.org/abs/2504.10479

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models
- 作者：Jinguo Zhu, Weiyun Wang 等（InternVL Team）
- 发表：arXiv preprint / 技术报告（2025）
- arXiv：<https://arxiv.org/abs/2504.10479>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

此前开源多模态模型的常见做法是：先训练纯文本 LLM，再外接视觉编码器与连接器，用多模态数据做对齐和指令微调。论文认为这种“后接”范式有两个问题：一是在单模态预训练中形成的语言表示与视觉输入之间存在分布差异，需要额外的对齐阶段来弥合；二是视觉能力被当作附加项，难以与语言能力在同一预训练目标中共同塑造。与此同时，高分辨率图像和多图、视频会显著增加视觉 token 数量，固定长度的位置编码也会限制长多模态上下文的可用范围。InternVL3 因此提出两个相互配合的问题：能否在单一预训练阶段把多模态数据与纯文本语料混合训练，使模型同时获得语言与视觉能力（原生多模态预训练）？以及如何让位置编码支持更长的视觉上下文，并在后训练和测试时进一步释放推理能力？

### 2. 核心贡献

第一，提出原生多模态预训练范式：不再先训练纯文本 LLM 再后接视觉，而是在一个预训练阶段内同时使用多模态数据和纯文本语料，联合优化同一个模型。第二，引入可变视觉位置编码（V2PE）：为视觉 token 分配更小、更灵活的位置增量，使模型能在不过度扩张位置窗口的前提下处理更长的多模态上下文。第三，完善后训练配方：在 SFT 之后使用混合偏好优化（MPO），缓解 teacher forcing 与自由生成之间的分布偏移，提升思维链推理。第四，测试时缩放：采用 Best-of-N 策略，用 VisualPRM-8B 作为评分器，在采样得到的多个回答中挑选最优。第五，发布 1B、2B、8B、9B、14B、38B、78B 等尺寸的 InternVL3 系列，并开放训练数据与模型权重；其中 78B 在 MMMU 上达到 72.2，成为当时开源模型的最高分。

### 3. 方法与结构

模型仍采用 ViT-MLP-LLM 骨架：视觉编码器为增量预训练的 InternViT（小尺寸用约 300M，大尺寸用 6B），后接随机初始化的 MLP 投影层和 LLM（InternLM3、Qwen2.5 等）。图像经动态切块（$448 \times 448$ tile）和 InternViT 得到视觉 token，再经 Pixel Unshuffle 把 token 数压缩到原来的四分之一，然后与文本 token 一起送入 LLM；支持多图和视频。核心改变在预训练：设多模态语料 $\mathcal{D}_{\text{mm}}$ 与纯文本语料 $\mathcal{D}_{\text{text}}$，预训练损失为

$$ \mathcal{L}_{\text{NTP}} = -\mathbb{E}_{(x,y)\sim\mathcal{D}_{\text{mm}}}\sum_{t}\log p_\theta(y_t\mid y_{<t},x) - \mathbb{E}_{u\sim\mathcal{D}_{\text{text}}}\sum_{t}\log p_\theta(u_t\mid u_{<t}). $$

与后接范式不同，这里 LLM、MLP 和 InternViT 都在混合数据上联合更新，文本语料补偿纯多模态数据中文本长度不足、知识覆盖有限的缺陷；由于视觉条件生成与文本建模共享同一组参数，语言与视觉表示可以在预训练中同步演化。V2PE 则修改位置索引的分配：为文本 token 使用步长 1，为视觉 token 使用更小的步长，

$$ p_t = p_{t-1} + \delta_t,\qquad \delta_t = 1 \ (\text{文本}),\quad 0<\delta_t\le 1\ (\text{视觉}). $$

这样一段包含 $N_v$ 个视觉 token 的序列只消耗不到 $N_v$ 个位置索引，长多模态序列可以在不扩展位置表的情况下放入原有上下文窗口；位置仍随 token 顺序变化，只是“单位位置的视觉 token 密度”被提高。后训练分两段：SFT 使用大规模多模态指令数据；MPO 使用偏好数据，其目标由偏好损失、质量损失和生成损失组成，

$$ \mathcal{L}_{\text{MPO}} = \mathcal{L}_{\text{pref}} + \mathcal{L}_{\text{quality}} + \mathcal{L}_{\text{gen}}, $$

偏好损失让模型相对参考模型更偏好 chosen 回答，质量损失学习单个回答的绝对质量，生成损失对 chosen 回答做逐 token 似然训练。测试时使用 VisualPRM 对每条候选回答打分，取分数最高者：

$$ y^{\star} = \arg\max_{k\in\{1,\ldots,N\}} R_{\phi}(x, y_k), $$

其中 $R_{\phi}$ 是 VisualPRM 评分器，论文的 Best-of-N 设置取 $N=8$。数据流上，图像与视频先经视觉编码器与 Pixel Unshuffle 得到视觉 token，再经 MLP 投影，与文本 token 拼接后送入 LLM；训练时按上述 NTP、SFT、MPO 三种目标依次优化，推理时可用 VisualPRM 对多次采样的 CoT 回答重排。

### 4. 数据、训练与实验设置

原生多模态预训练的数据由两部分组成：多模态数据延续 2.5 的来源，覆盖 caption、通用 VQA、数学、图表、OCR、知识 grounding、文档理解、多轮对话和医学数据，并新增真实世界任务数据，如 GUI 操作、工具使用、3D 场景感知和视频理解；纯文本数据来自 InternLM2.5 的预训练语料，并补充开源文本语料以增强知识与数学推理。论文指出预训练数据总量相对 2.5 没有增加，但数据构成与训练方式改变，且 ViT、MLP、LLM 的权重都被更新。SFT 数据从 2.5 的约 16.3M 增至约 21.7M，新增工具调用、3D 场景、GUI、科学图示、创意写作和多模态推理样本。MPO 阶段的偏好数据约 300K，来自 MMPR v1.2，用 SFT 后的 8B、38B、78B 模型采样构造回答，所有模型在同一批偏好数据上训练。评测覆盖推理与数学（MMMU、MathVista、MathVision、MathVerse、DynaMath、WeMath、LogicVista）、OCR 与文档（AI2D、ChartQA、TextVQA、DocVQA、InfoVQA、OCRBench、SEED-2 Plus、CharXiv、VCR）、多图与真实场景（BLINK、Mantis、MMIU、MuirBench、MMT、RealWorldQA、MME-RW、WildVision、R-Bench）、综合与幻觉（MME、MMBench、MMVet、MMStar、HallBench、MMHal、CRPE、POPE）等类别；对比模型包括 InternVL2.5、Qwen2.5-VL、GPT-4o、Claude 3.5 Sonnet、Gemini 1.5/2.0 等。测试时缩放则对推理与数学任务使用 VisualPRM-8B 做 Best-of-8。

### 5. 主要结果与证据

最直接的证据是 InternVL3-78B 在 MMMU 上达到 72.2，高于 2.5-78B 的 70.0，并在抽象声明中被称为新增的开源最优；论文称其综合表现可与 GPT-4o、Claude 3.5 Sonnet、Gemini 2.5 Pro 等闭源模型相比，同时保持较强的纯语言能力。小尺寸上，InternVL3-8B 的 MMMU 从 2.5-8B 的 56.2 提升到 62.7，数学综合从 32.8 提升到 44.3，OCR 文档综合从 79.6 提升到 81.3，多图综合从 55.9 提升到 58.2，真实场景综合从 65.3 提升到 69.2；这些同步提升被用来支持“原生多模态预训练同时改善视觉理解、推理与通用能力”的论点。作者还指出，InternVL3 系列在纯文本评测上优于对应的 Qwen2.5 系列，说明混合文本语料与联合训练没有牺牲语言能力。MPO 的独立证据来自相邻工作：2.5-MPO 报告显示 MPO 能在各尺度上带来约 2 分的 OpenCompass 平均提升；在 InternVL3 中，MPO 被用于缓解 SFT 与推理生成之间的分布偏移。测试时缩放的证据是：对 8B 模型，VisualPRM Best-of-8 把 MMMU 从 62.7 提升到 66.0，把数学综合从 44.3 提升到 50.2（MathVista 从 71.6 到 75.2）；对 78B，数学综合从 54.6 提升到 56.5。不过增益并非均匀，例如 78B 的 MathVision 在 Best-of-8 下从 43.1 降到 40.8，说明评分器与采样噪声会影响个别基准。总体而言，论文的证据链是：原生预训练提升基础能力，MPO 修正后训练分布偏移，VisualPRM 在测试时用额外采样换取困难推理任务的提升。

### 6. 局限与影响

局限方面：第一，原生多模态预训练依赖混合语料规模与配比，需要大量高质量多模态数据和纯文本语料，数据收集、清洗、版权与复现成本都很高；数据配比和课程设置的细节也会显著影响结果。第二，V2PE 只是改变了位置索引的消耗方式，缓解的是“位置窗口不够用”，并不降低 self-attention 关于序列长度的二次计算成本；视觉 token 的实际计算与显存开销仍随分辨率增长。第三，MPO 依赖偏好数据质量，300K 样本的覆盖范围和奖励构造方式决定收益上限，论文报告的是整体收益，具体任务上并非一致提升。第四，测试时缩放使用 VisualPRM 在候选回答中挑选最优，一方面增加采样和打分开销，另一方面依赖评分器泛化能力；当评分器偏好错误模式时，Best-of-N 可能选到错误答案，78B 在 MathVision 上的回落就是提醒。第五，模型仍可被提示诱导、产生幻觉和在长尾领域失败；评测以公开基准为主，存在数据污染与“基准刷分”风险；78B 规模也不适合端侧部署。第六，该报告是技术报告，实验细节与数据组成仍在演进。影响方面，InternVL3 把“原生多模态预训练”推到开源社区前台，与后续工作一起改变了很多模型的训练范式；V2PE 被用于后续版本的上下文扩展，MPO 与 VisualPRM 的测试时缩放成为后训练和评测的常见组件；其开源数据和权重的承诺也推动了可复现研究。后续 InternVL3.5 在此基础上将后训练扩展为 Cascade RL，并加入视觉分辨率路由和解耦部署，以解决推理与效率问题。

### 7. 阅读路线与思考题

建议先读摘要与引言，明确“原生多模态预训练、V2PE、MPO、测试时缩放”四件事；再读预训练章节，关注多模态数据与文本数据的配比、训练阶段和 V2PE 的位置分配；随后读 SFT 与 MPO 的数据构造和损失组成；最后看主实验表与 VisualPRM 的 Best-of-N 结果。思考题：(1) “先训文本 LLM 再后接视觉”和“原生多模态预训练”在优化目标与数据流上的区别是什么？各自可能有什么代价？(2) V2PE 用更小的位置步长容纳更多视觉 token，这会改变模型对相对位置的感知吗？它解决和没有解决哪些成本？(3) 为什么论文要把视觉 token 压缩到四分之一？这与 V2PE 的目标是否重叠？(4) MPO 的三项损失分别补什么信号？为什么说 SFT 与自由生成之间存在分布偏移？(5) VisualPRM 评分器如何与 Best-of-8 配合？什么情况下增加采样反而会降低分数？(6) 原生预训练带来的语言能力提升，可能与哪些数据或训练因素混杂？如何设计更干净的对照实验？(7) 相比 InternVL3，3.5 的 Cascade RL 试图补足哪一环？

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL3-8B）](https://huggingface.co/OpenGVLab/InternVL3-8B)

## 学习仓库与补充资料

- [InternVL 官方 README 与训练说明](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. native multimodal pretraining 与先训练 LLM 再接入视觉有什么差别？
2. V2PE（Variable Visual Position Encoding）有什么作用？
3. 图文混合训练如何处理不同任务的 loss 和模板？
4. test-time scaling 对结果有什么影响？
5. InternVL3 与 InternVL2.5 最关键的变化是什么？

## 机制实验（本地可跑）

本地运行 InternVL3-8B，对比 InternVL2.5-8B 在 OCR、图表、多图任务上的输出；尝试用官方 prompt 模板复现一组评测结果。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：51 · InternVL 2.5](../51-internvl-2.5/README.md) · [下一站：53 · InternVL 3.5 →](../53-internvl-3.5/README.md)
