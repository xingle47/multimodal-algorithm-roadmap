# 48 · Qwen3-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Qwen3-VL Technical Report**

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

Qwen3-VL 是 Qwen 系列当时最新的多模态模型家族，重点看 interleaved-MRoPE、DeepStack、长上下文和推理模式。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

Qwen3-VL 是本课写作时 Qwen 系列最新的多模态模型家族，关键词包括 interleaved-MRoPE、DeepStack、256K 上下文、thinking 模式和 dense/MoE 两种规格。本课聚焦其中一个核心：DeepStack 的多层视觉特征融合；其余机制先建立概念，再在真实模型实验中验证。

## 1. 这课解决什么问题

普通 ViT 只把最后一层特征交给连接器，再送入语言模型。最后一层语义强，但边缘、纹理、小字和局部结构可能在深层被稀释；只取最后一层，细粒度信息容易丢失。Qwen3-VL 的 DeepStack 把视觉编码器多个深度的特征直接接入语言模型的不同层，让模型在不同抽象层级使用视觉信息。

另一个问题是长上下文：256K 的上下文窗口意味着模型可以容纳更多图像 token、视频帧和文档页，但注意力成本、KV cache 和推理延迟也随之上升。interleaved-MRoPE 则改进时空位置编码，服务长视频和空间定位；thinking 模式让模型在回答前显式推理，instruct 模式直接回答；dense 与 MoE 是两种容量/计算取舍。读完后应能解释 interleaved-MRoPE 如何同时建模空间和时间、DeepStack 为什么要融合多层特征、256K 上下文对图像/视频/文档的意义、instruct 与 thinking 的适用场景，以及 dense 与 MoE 如何选择。

## 2. 前置知识

需要理解 ViT 的层级特征：浅层保留边缘/纹理，深层语义更强；理解连接器（projector/MLP）如何把视觉特征映射到语言模型维度；理解 M-RoPE 的三轴位置编码（课程 46）和注意力复杂度。还要知道上下文窗口、KV cache、token 预算、自回归生成和思维链。MoE 部分需要知道“专家”与“路由”：每个 token 只激活部分专家，总参数量大但激活参数量小。

本课实现把 LLM 换成分类头，因此重点是 DeepStack 的融合公式和形状：每层特征 $(B,N,D)$，各自投影后加深度 embedding，再求和、LayerNorm。读者应能读懂 `DeepStackFusion` 的 `projs`、`level_embed` 和 `norm`，以及 `MiniQwen3VL` 如何收集两层特征。

## 3. 核心概念与公式

**DeepStack 融合。** 设第 $l$ 层视觉特征为 $F_l\in\mathbb{R}^{N\times D}$，共有 $L$ 层。DeepStack 对每层做线性投影 $P_l$，再加一个可学习的深度标记 $e_l$，然后融合：

$$
F_{\text{fused}} = \mathrm{LayerNorm}\left(\sum_{l=1}^{L}(P_l(F_l)+e_l)\right)
$$

本课 $L=2$，$F_1$、$F_2$ 都是 $(B,64,64)$，投影后仍为 $(B,64,64)$，$e_l$ 是 $(1,1,64)$ 的可学习向量，广播到每个 token。求和后 LayerNorm，再平均池化分类。这里的“深度标记”告诉模型这个特征来自浅层还是深层；没有它，不同层的特征混在一起，模型难以区分抽象层级。

**interleaved-MRoPE。** M-RoPE 把 head 维度切成 $t/h/w$ 三段，每段用自己的坐标旋转；interleaved-MRoPE 则把 $t/h/w$ 三个坐标按频率交错分配到 head 维度，使每个频段都同时包含时间、高度、宽度信息，而不是各占一段。这样能更充分地利用频率谱，对长视频的时间建模和图像的空间建模都更灵活。图像的时间坐标仍可取常数，视频的时间坐标随帧/时间戳变化；具体实现细节以技术报告为准。

**256K 上下文。** 上下文窗口是模型一次能处理的 token 总数。256K 意味着可以放入更多图像 token、视频帧或文档页，但注意力计算随序列长度增长，KV cache 也随长度增长。长上下文不是免费的：需要窗口注意力、token 合并、DeepStack、M-RoPE 等机制配合，还需要推理框架的显存管理。

**thinking 与 instruct。** instruct 模式直接给答案，延迟低、token 少，适合简单问答、OCR、格式转换；thinking 模式先输出推理过程再给答案，适合复杂推理、数学、多步定位，但 token 更多、延迟更高，也可能产生冗长或错误的推理。选择模式要看任务难度、延迟预算和评测指标，不能默认 thinking 一定更好。

**dense 与 MoE。** dense 模型每个 token 激活全部参数；MoE 模型每个 token 只激活部分专家，总参数量更大但激活参数量更小，通常能在相近计算下增加容量。代价是显存要容纳全部专家、路由和负载均衡更复杂、部署更麻烦。选择时要看显存、延迟、吞吐和精度，而不是只看总参数量。

## 4. 模型结构 / 算法流程与数据流

本课 `impl/core.py` 的数据流：

$(B,3,32,32)$ $\to$ `PatchEmbed`（$4\times4$ 卷积）$\to$ $(B,64,64)$

$\to$ 加可学习 `pos_embed`$(1,64,64)$ $\to$ $(B,64,64)$

$\to$ `TransformerEncoderLayer` $\times 2$：每层输出都收集到 `features` 列表

$\to$ `DeepStackFusion`：对每层做 `proj_i(feature_i) + level_embed_i`，求和后 $\mathrm{LayerNorm}$ $\to$ $(B,64,64)$

$\to$ 对 64 个 token 求平均 $\to$ $(B,64)$ $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(64,10)$。

`PatchEmbed` 把 $32\times32$ 图像变成 $8\times8$ 网格、64 个 64 维 token。`DeepStackFusion` 用 `nn.ModuleList` 保存每层的线性投影，用 `level_embed` 保存深度标记，`forward` 中累加各层结果并归一化。`MiniQwen3VL` 的 `forward` 逐层前向，把每层输出 append 到 `features`，再调用融合、平均池化和分类头。

真实 Qwen3-VL 的 DeepStack 把 ViT 多个深度的特征经投影后注入 LLM 的不同层，而不是只把最后一层交给连接器；interleaved-MRoPE 在语言模型侧处理文本/图像/视频的位置；256K 上下文、thinking 模式和 dense/MoE 规格属于模型与推理配置。

## 5. 训练目标与推理流程

本课是 10 类分类，损失为交叉熵，优化器 AdamW、学习率 2e-3、weight_decay 1e-4、batch 64、15 epochs。`impl/results.md` 报告 83,530 个参数、最终 test_acc=0.4258、test_loss=1.7120；训练 loss 与测试 loss 有差距，小数据下仍过拟合。它验证了 64 个图像 token 经过两层 ViT encoder、两层输出被各自投影并加深度 embedding 后融合、最终分类的流程，不是 Qwen3-VL 的完整训练。

真实 Qwen3-VL 的训练涉及大规模多模态预训练、指令微调和推理模式训练；具体数据配比、损失和阶段以技术报告为准。推理时，图像/视频/文档先编码成视觉 token，经 DeepStack 注入 LLM；interleaved-MRoPE 提供时空位置；模型按 instruct 或 thinking 模式生成回答。长上下文任务还要做 token 预算、帧采样和显存管理；dense/MoE 版本的选择会影响延迟和显存。

从 Qwen2.5-VL 到 Qwen3-VL，升级点包括 interleaved-MRoPE、DeepStack、256K 上下文、thinking 模式和 dense/MoE 规格；这些升级分别对应时空位置、视觉细节、长输入、推理能力和容量/计算取舍。读后续模型时，可以把它们放在同一张“位置编码—视觉特征—上下文—推理模式—模型规格”的表里比较。

## 6. 关键设计取舍与常见误区

**DeepStack 不是模型集成。** 它不是训练多个模型再投票，而是把同一个 ViT 不同深度的特征投影、加深度标记后融合。浅层保留边缘/纹理，深层语义更强；融合让 LLM 同时使用不同抽象层级。层数不是越多越好：每多一层就多一次投影和注入，计算和显存上升，且浅层特征可能噪声更大。

**interleaved-MRoPE 不是三维绝对位置编码。** 它仍然旋转 $Q/K$，使注意力依赖相对位置；区别在于 $t/h/w$ 三个坐标在 head 维度上的分配方式。M-RoPE 分段、interleaved-MRoPE 交错，目标都是让时空位置进入注意力，但频率利用方式不同。不要把“交错”理解成“把三个坐标相加”。

**256K 不是免费容量。** 上下文越长，注意力、KV cache 和延迟越高；长视频还要抽帧，长文档还要分页/压缩。256K 的意义是“能放更多 token”，不是“所有 token 都同等重要”。实际系统仍要做 token 预算和检索/压缩。

**thinking 不是总比 instruct 好。** thinking 增加推理 token，适合复杂任务；简单任务用 thinking 可能更慢、更贵，甚至因过度推理而答错。评测时要同时看准确率、token 数和延迟，不能只看准确率。

**dense 与 MoE 不是“参数越多越好”。** MoE 总参数量大，但每个 token 只激活部分专家；显存要装下全部专家，路由和负载均衡也会带来工程复杂度。dense 更简单、延迟更可预测。选择要看部署约束。

**常见误区。** “DeepStack 就是把多层特征拼起来”不准确，本课是投影后加深度标记再求和；“interleaved-MRoPE 是绝对位置编码”错误；“256K 上下文就能理解任意长视频”忽略了抽帧和 token 预算；“thinking 模式一定更准”不成立；“MoE 参数量大所以一定更慢”也不对，激活参数和路由才是关键；“本课的 DeepStack 就是 Qwen3-VL 的完整 DeepStack”错误。

## 7. 与本课机制实验的对应

`impl/core.py` 的函数与机制对应：`PatchEmbed` 产生图像 token，`DeepStackFusion` 实现多层特征投影、深度标记、求和和 LayerNorm，`MiniQwen3VL` 串起两层 encoder、特征收集、融合、平均池化和分类。`impl/run.py` 的 `evaluate`、`main` 负责训练与测试。

`impl/results.md` 验证了：64 个图像 token 经过两层 ViT encoder；两层输出被各自投影并加深度 embedding 后融合；最终准确率 42.58%，高于随机 10%；训练 loss 与测试 loss 有差距，小数据下仍过拟合。

课程 README 的机制实验要求在 5090 上跑 Qwen3-VL-4B/8B Instruct，测试多图、长文档和视频，比较 instruct 与 thinking 模式的准确率、token 延迟和显存；显存不足时优先尝试量化版本。当前 `impl` 没有加载官方权重，也没有 interleaved-MRoPE、256K、thinking 或 MoE，因此这部分需要额外完成。可做的消融：去掉 DeepStack（只用最后一层）、改变融合层数、去掉 level embedding、把求和换成拼接、比较浅层/深层特征单独使用，观察准确率和训练稳定性。

## 8. 自测与论文阅读提示

合上材料回答：1）interleaved-MRoPE 如何同时建模空间和时间位置？2）DeepStack 为什么要融合 ViT 的多层特征？3）256K 上下文窗口对图像/视频/文档有什么意义？4）instruct 和 thinking 模式分别适合什么任务？5）dense 和 MoE 版本如何选择？6）DeepStack 与模型集成、interleaved-MRoPE 与三维绝对位置编码的区别是什么？

阅读 Qwen3-VL 技术报告（arXiv:2511.21631）时，先看整体架构和 interleaved-MRoPE，再看 DeepStack 的多层特征注入、256K 上下文、thinking 模式与 dense/MoE 规格，最后看多图、长文档、视频和推理评测。注意论文的模型规模、上下文长度和分数与本课 $32\times32$、两层 ViT 的 toy 实验不是同一量级。读完后用一段话说明：DeepStack 解决了“只取最后一层丢失细节”的什么问题，以及为什么长上下文还需要位置编码和 token 预算配合。官方代码与权重见 QwenLM/Qwen3-VL。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Qwen3-VL Technical Report
- 作者：Qwen Team
- 发表：arXiv preprint / 技术报告（2025）
- arXiv：<https://arxiv.org/abs/2511.21631>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

Qwen3-VL 是 Qwen 系列截至该技术报告发布时能力最强的视觉语言模型家族。此时 VLM 已从基础视觉感知发展到多模态推理，应用扩展到长上下文理解、STEM、GUI 理解和智能体工作流；但一个重要前提是：多模态训练不能侵蚀底层语言模型的文本能力，多模态模型应在语言基准上至少不弱于其纯文本骨干。现有系统在这几方面仍有薄弱环节：模型常只取视觉编码器最后一层特征交给语言模型，浅层边缘、纹理和小字等细节可能在深层被稀释；Qwen2.5-VL 使用的 M-RoPE 把嵌入维度粗分成时间、水平、垂直三段，论文观察到这会形成不平衡的频率谱并影响长视频理解；Qwen2.5-VL 把 M-RoPE 的时间位置 ID 与绝对时间绑定，长视频会产生很大且稀疏的位置 ID，并且需要在各种帧率上均匀采样训练数据，数据构造成本高；此外，纯文本数据与多模态数据在 token 数和损失尺度上不平衡，长上下文、长文档、长视频和复杂推理仍需更强的建模与训练。

Qwen3-VL 要回答的问题因此包括：如何在不增加额外上下文长度的前提下利用 ViT 多个深度的视觉特征，使语言模型在多个抽象层级上接触视觉信息？如何让时空位置编码在低、高频段上更均衡，支持长视频和空间定位？如何用一种更直接、可解释的方式把视频帧的时间戳注入模型，而不是只依赖位置 ID 的稀疏编码？如何在原生 256K 上下文下平衡纯文本与多模态学习，并通过推理与智能体训练提升复杂视觉任务？最后，如何用 dense 与 MoE 两种规格覆盖从边缘设备到大规模部署的不同延迟—质量需求？

### 2. 核心贡献

第一，提出 interleaved-MRoPE：不再把嵌入维度切成时间、水平、垂直三段，而是把 $t/h/w$ 三个坐标交错分配到整个嵌入维度的低频和高频频段中，使每个时空轴在低、高频段上都有均衡表示，从而改善长视频和时空定位。第二，提出 DeepStack 视觉—语言融合：从视觉编码器三个不同层抽取特征，用专门的视觉—语言合并器投影成视觉 token，并直接加到语言模型前三个层的隐藏状态上，在不增加上下文长度的前提下引入低层到高层的丰富视觉信息。第三，用显式文本时间戳替代 Qwen2.5-VL 的绝对时间位置编码：在每个视频时间 patch 前加上形如 `<3.0 seconds>` 的时间戳字符串，训练时同时使用秒和时分秒格式，以更直接的方式支持视频时间定位和密集描述。第四，在训练与数据上，采用平方根归一化的逐 token 损失和平方根重加权以平衡纯文本与多模态目标；将预训练上下文扩展到 256K；提供 dense（2B、4B、8B、32B）与 MoE（30B-A3B、235B-A22B）共六个规模，并分化为非 thinking 与 thinking 两类后训练模式。第五，在预训练后训练中引入长链思维 SFT、强到弱知识蒸馏、可验证奖励的强化学习以及“用工具看图”的多轮智能体强化学习，在视觉推理、OCR/文档、2D/3D grounding、长视频和 GUI 智能体等任务上取得领先或强竞争力，同时保留 Qwen3 的纯文本能力。

### 3. 方法与结构

整体仍是“视觉编码器 + 视觉—语言合并器 + 大语言模型”的三段式结构。视觉编码器改为 SigLIP-2，默认使用 SigLIP2-SO-400M，2B/4B 小模型使用 SigLIP2-Large（300M）；在官方预训练权重上继续训练以支持动态输入分辨率，采用 2D-RoPE，并根据输入尺寸插值绝对位置嵌入（CoMP 思路）。合并器仍把 $2\times2$ 视觉特征经两层 MLP 压缩成一个视觉 token，与 LLM 隐藏维度对齐；此外为 DeepStack 配备专用合并器。语言模型使用 Qwen3 骨干：dense 版本为 2B、4B、8B、32B，MoE 版本为 30B-A3B 和 235B-A22B；旗舰 235B-A22B 总参数 235B，每个 token 激活 22B。

interleaved-MRoPE 是对 M-RoPE 的修正。Qwen2-VL 的 M-RoPE 把 head 维度分成时间、高度、宽度三组，每组使用各自的旋转频率与坐标；Qwen3-VL 指出这种连续分段造成频率谱不均衡，因此把 $t$、$h$、$w$ 三个坐标交错地分配到嵌入维度上：对每个频率对 $i$，选择一个坐标 $c_i$（在 $t$、$h$、$w$ 中交错），用

$$
\theta_i = p_{c_i}\omega_i
$$

生成该维度的旋转角，再对 $Q/K$ 做旋转。这样每个时空轴都能出现在低频和高频位置，避免某一坐标只占某一段频率。对文本，三个坐标仍可退化为相同位置；对图像，$t$ 为常数、$h$ 与 $w$ 为空间坐标；对视频，$t$ 随帧递增。论文强调该改进主要服务于长视频时间建模和空间—时间位置关系。

DeepStack 是对“只看最后一层”的修正。设视觉编码器三个不同深度的特征为 $F_k$（$k=1,2,3$），各自由专用合并器投影为视觉 token 序列：

$$
T_k=\mathrm{Merger}_k(F_k),\qquad H^{(j_k)}\leftarrow H^{(j_k)}+T_k
$$

其中 $H^{(j_k)}$ 是语言模型第 $j_k$ 层隐藏状态，实验中将三个层级的视觉 token 直接加到语言模型前三个层。浅层特征保留边缘、纹理和局部结构，深层特征提供语义；相加而非拼接使上下文长度不增加，只增加少量计算和参数。与 Qwen2.5-VL 只把最终视觉序列接到 LLM 输入相比，DeepStack 让语言模型在早期的三个层就能接触多级视觉信息，尤其有利于细粒度文字、图表和定位。

视频时间编码改用显式文本时间戳。Qwen2.5-VL 把时间位置 ID 与绝对时间对齐，Qwen3-VL 认为这在长视频中会产生很大且稀疏的 ID，并且需要覆盖各种帧率的均匀训练采样；因此改为在每个视频时间 patch 前添加文本时间戳 token，例如 `<3.0 seconds>`，训练同时使用秒和“时:分:秒”（HMS）格式。这一设计相当于用文本 token 直接表示时间，省去了时间位置 ID 的稀疏扩展，代价是稍微增加上下文长度，但能更直接地支持视频 grounding 和 dense captioning，也不要求训练数据按帧率均匀覆盖。

预训练分四个阶段（Table 1）：S0 视觉—语言对齐，只训练合并器 67B token，序列长度 8,192，数据为图像描述、视觉知识和 OCR；S1 多模态预训练，解冻全部参数，约 1T token、序列 8,192，数据加入交错图文、grounding、VQA、STEM 和少量视频；S2 长上下文预训练，约 1T token、序列 32,768，提高纯文本比例并增加视频和 Agent 数据；S3 超长上下文适应，100B token、序列 262,144，重点训练长视频和长文档。训练目标使用逐 token 的下一个 token 负对数似然，但把损失从“按样本平均”改为平方根归一的逐 token 损失，并对纯文本与多模态损失做平方根重加权，以免视觉 token 众多的多模态样本过度影响文本能力。后训练分三步：SFT 先在 32K、再在 256K 上下文上训练，约 120 万条样本，纯文本占约三分之一、图文和视频文本占约三分之二，并为 thinking 模型准备长链思维冷启动数据；强到弱蒸馏用 off-policy 和 on-policy 方式让强教师模型向学生模型迁移推理能力；强化学习以约 3 万条 RL 查询为基础，按任务筛选样本，使用 SAPO 等策略梯度算法，并配合规则奖励与模型奖励。论文还专门做了两阶段的“用工具看图”训练：先用约 1 万条 grounding 冷启动数据让模型学会“思考、调用工具、分析反馈、作答”，再用蒸馏生成的约 12 万条多轮智能体交互数据做工具集成强化学习；奖励包括答案正确性、多轮推理质量、工具调用次数，以避免模型退化成只调用一次工具。

### 4. 数据、训练与实验设置

模型家族共六个规模：dense 的 Qwen3-VL-2B、4B、8B、32B，以及 MoE 的 Qwen3-VL-30B-A3B（总 30B、激活 3B）和 Qwen3-VL-235B-A22B（总 235B、激活 22B）；每个规模都提供 non-thinking（Instruct）与 thinking 两类后训练版本。上下文长度为原生 256K token，支持文本、图像和视频的交错输入；在 Needle-in-a-Haystack 评测中可通过 YaRN 位置外推到约 100 万 token（约 2 小时视频），论文报告此时仍保持 99.5% 准确率。预训练各阶段 token 预算与序列长度为 S0 67B/8,192、S1 约 1T/8,192、S2 约 1T/32,768、S3 100B/262,144；S0 只训练合并器，S1 至 S3 训练全部参数。后训练 SFT 数据约 120 万条，长链思维冷启动数据强调数学、代码、逻辑推理、视觉问答、OCR、2D/3D grounding、视频分析、STEM 和 Agent 任务，并进行难度筛选、多模态必要性筛选和回答质量过滤；RL 数据约 3 万条，先剔除全部 16 个回答都错误的查询，并过滤通过率超过 90% 的简单样本。训练数据包括图像描述、交错图文、视觉知识、OCR、VQA、数学/STEM、视觉 grounding、3D 空间与 3D grounding、视频与视频定位、长文档、代码、GUI 与 Agent 交互数据及纯文本数据；OCR 语言覆盖从 Qwen2.5-VL 的 10 种非中英语种扩展到 39 种。

评测覆盖大量基准：综合视觉问答包括 MMBench、RealWorldQA、MMStar、SimpleVQA；多模态推理包括 MMMU、MMMU-Pro、MathVista、MathVision、MathVerse、DynaMath、LogicVista、VisualPuzzles、VisuLogic、ZeroBench、VLMsAreBlind 等；指令与幻觉相关包括 MM-MT-Bench、HallusionBench、MIA-Bench；OCR/文档包括 CC-OCR、OmniDocBench、OCRBench、OCRBench_v2、DocVQA、InfoVQA、AI2D、ChartQA、CharXiv 和长文档 MMLongBench-Doc；视频包括 Video-MME、LVBench、MLVU、LongVideoBench、EgoSchema、TempCompass 等；2D/3D grounding 包括 RefCOCO/+/g、ODinW-13、CountBench 及 3D grounding 基准；Agent 包括 ScreenSpot、ScreenSpot Pro、AndroidControl、OSWorld 等。对比模型包括 Qwen2.5-VL-72B、Gemini-2.5-Pro、GPT-5 系列、Claude Opus 4.1 等；论文还按规模与 GPT-5-Nano、GPT-5-mini、Gemini-2.5-Flash 等小模型比较。消融主要包括视觉编码器 Qwen3-ViT 与 SigLIP-2 的对比、DeepStack 的有无，以及长视频 Needle-in-a-Haystack 测试。

### 5. 主要结果与证据

Qwen3-VL-235B-A22B-Thinking 在 MMStar 上达到 78.7；论文称 Gemini-2.5-Pro 的 thinking 模式综合最好，但 Qwen3-VL 差距不大。非 thinking 模式下，Qwen3-VL-235B-A22B-Instruct 在 MMBench 取得 89.3/88.9（英/中）、RealWorldQA 取得 79.2；32B-Thinking 在 MMBench 取得 89.5/89.5、RealWorldQA 79.4；小模型中 8B-Thinking 在 MMBench-EN 为 85.3、MMStar 为 75.3，2B-Thinking 对应 79.9 与 68.1。多模态推理方面，Instruct 在 MathVista-mini、MathVision、MathVerse-mini、DynaMath、ZeroBench、VLMsAreBlind、VisuLogic、VisualPuzzles 等多项基准上取得非 thinking 或低 thinking 预算模型中的最好或 SOTA 结果，Thinking 在 MathVista-mini、MathVision、MathVerse-mini、ZeroBench、LogicVista、VisuLogic 上达到 SOTA 或领先。对齐与指令保持方面，Thinking 在 HallusionBench 上超过 Gemini-2.5-Pro、GPT-5、Claude Opus 4.1 分别约 3.0、1.0、6.3 个百分点，并在 MIA-Bench 综合最佳，在数学和文本子任务上超过 GPT-5-high-thinking 10.0 和 5.0 个百分点。这些是论文自身表格中的结果，应结合其 thinking 预算、参考答案与评测协议理解。

OCR 与文档是重点提升方向：论文报告 235B-A22B 在 CC-OCR、OmniDocBench 等解析基准以及 OCRBench、OCRBench_v2 等综合 OCR 基准上确立新 SOTA，Instruct 在 OCR 解析上略微优于 Thinking；DocVQA、InfoVQA、AI2D、ChartQA、CharXiv 等 OCR 相关 VQA 上两类模型均表现强，CharXiv 推理子集上 Thinking 超过 Instruct、仅次于 GPT-5-thinking 与 Gemini-2.5-Pro-Thinking。长文档 MMLongBench-Doc 上，235B-A22B 的 Instruct/Thinking 总体准确率分别为 57.0%/56.2%，为 SOTA。多语言 OCR 覆盖 39 种语言，在 32 种语言上的准确率超过 70%。2D/3D grounding 方面，模型在 RefCOCO/+/g、开放词表检测 ODinW-13、计数 CountBench 和 3D grounding 基准上进行了系统评估，测试覆盖从框定位、点定位、计数到 3D 空间位置和关系推理。视频方面，模型在长视频基准上表现强；Needle-in-a-Haystack 实验中，视频按 1 FPS 均匀采样并动态调整分辨率以维持固定视觉 token 预算，模型在 30 分钟（约 256K token）以内达到 100% 准确率，经 YaRN 外推到约 100 万 token（约 2 小时视频）时仍保持 99.5%。

消融和机制证据提供了更细的因果线索。视觉编码器替换的消融（Table 11）显示：在 CLIP 预训练阶段，Qwen3-ViT 相比 SigLIP-2 在 ImageNet-1K 等标准分类基准上互有胜负（如 ImageNet-1K 84.2 到 84.6、ImageNet-R 96.1 到 95.7），但在作者构建的 OmniBench 上从 36.9 大幅提高到 45.5；把它接到同一个 1.7B Qwen3 语言模型并训练 1.5T token 后，VLM 阶段多项任务提升，例如 OCRB 77.2 到 78.7、AI2D 74.1 到 76.2、RLWDQA 58.7 到 66.1、InfoVQA 65.3 到 67.0、Omni 50.1 到 53.0。DeepStack 消融（Table 12，内部 15B-A2B LLM、200B token 预训练、无后训练）显示平均分从 74.7 提高到 76.0，AI2D 81.8 到 83.2、OCRB 81.0 到 83.6、InfoVQA 71.9 到 74.2、ChartQA 81.5 到 83.3、DocVQA 89.5 到 91.1、MMMU 52.9 到 54.1、MMStar 55.5 到 57.7；TVQA 80.6 到 80.5 基本持平。实验特别将增益解释为“融合丰富视觉信息对细粒度理解（尤其 InfoVQA、DocVQA）的帮助”。

### 6. 局限与影响

Qwen3-VL 的局限首先在于长上下文的成本：原生 256K 仍是有限窗口，超过后需截断、检索或依赖 YaRN 等外推（论文的 1M token 结果也是外推）；注意力计算和 KV cache 随序列增长，长文档/长视频的 token 预算、帧采样与显存管理仍是工程约束。其次，显式文本时间戳会增加上下文长度并依赖准确的时间戳元数据；视频仍以采样帧为输入，快速动作和极长时段也需额外策略。DeepStack 增加多层特征投影和注入的参数、计算与实现复杂度；interleaved-MRoPE 的频率分配仍有超参数（交错顺序、各轴频率）需要验证。第三，thinking 模式和工具集成强化学习需要更多推理 token、延迟与训练环境，论文也报告早期模型会退化成“只调用一次工具”来刷奖励，需要通过工具调用奖励纠正；RL 的奖励设计和教师蒸馏也带来偏置或过拟合风险。第四，MoE 版本（尤其 235B-A22B）虽然每 token 仅激活 22B 参数，但部署时必须容纳全部专家，显存、路由和负载均衡复杂；3D grounding 数据来自多传感器标注、存在遮挡和噪声，GUI/OS 智能体基准的绝对成功率仍有限，OCR 文本仍可能误识别，长文档和开放世界仍可能产生幻觉。最后，论文称模型在多数语言基准上超过/保持纯文本对应模型，但这依赖损失重加权与数据混合，不能保证所有规模、所有语言都无损。

影响方面，Qwen3-VL 把 Qwen 系列推进到“256K 原生上下文 + DeepStack 多层视觉融合 + interleaved-MRoPE 时空位置 + 文本时间戳 + dense/MoE + Instruct/Thinking + 视觉工具智能体”的组合，是 2025 年后开源多模态大模型的重要基线。它给出的不只是更高的分数，还包括一整套可复用的设计经验：用多层视觉特征缓解最后一层的细节损失；用频率交错的 M-RoPE 缓解长视频的频谱偏差；用文本时间戳替代绝对时间位置 ID 以降低长视频位置稀疏性；用平方根损失重加权保护纯文本能力；用冷启动 SFT、蒸馏和 RL 构建 thinking 与工具使用能力。这些经验很可能被后续多模态模型借鉴，其开源权重（Apache 2.0）也便于研究和部署。

### 7. 阅读路线与思考题

阅读顺序建议：先看摘要和引言，抓住三条架构升级（interleaved-MRoPE、DeepStack、文本时间戳）和三条训练/系统线索（256K 上下文、平方根重加权、dense/MoE 与 Instruct/Thinking）；再读第 2 节，对照 Qwen2.5-VL 理解 interleaved-MRoPE 的“分段变交错”、DeepStack 的“多层 ViT 注入前三个 LLM 层”和文本时间戳的动机；随后读第 3 节的四阶段预训练（S0 只训合并器、S1/S2 扩上下文、S3 超长上下文）与平方根归一化损失；然后读第 4 节后训练的三阶段（SFT、强到弱蒸馏、RL）和“用工具看图”的两阶段训练；最后读第 5 节的各任务结果、Qwen3-ViT 与 DeepStack 消融、长视频 Needle 测试。阅读时把论文的 256K、235B-A22B、1M 外推和课程的小规模实验分开，不要把消融用的内部 15B-A2B 数字当成正式发布的 235B 模型结果。

思考题：1）M-RoPE 的连续分段为什么会导致频率谱不均衡，interleaved-MRoPE 如何保证每个时空轴在低、高频段都出现？2）DeepStack 为什么选 ViT 的三个层并向语言模型前三个层注入，与只取最后一层、与“多模型集成”分别有什么区别？3）DeepStack 相加而不拼接为什么能避免增加上下文长度，代价是什么？4）Qwen2.5-VL 的绝对时间 MRoPE 在长视频中为什么会产生大而稀疏的 ID，Qwen3-VL 的文本时间戳如何解决、又引入了什么代价？5）四阶段预训练中 S0 为什么只训练合并器，S1/S2/S3 的序列长度、纯文本比例和数据重点如何变化？6）为什么多模态与纯文本的损失需要做平方根归一与重加权，如果不做会出现什么问题？7）后训练的 SFT、蒸馏和 RL 各自解决什么，thinking 模型为什么还需要长链思维冷启动和多轮工具使用训练？8）Qwen3-ViT 的消融为什么在 OmniBench 上收益大、在 ImageNet-R/S 上略有下降，这说明数据/评估与编码器能力之间是什么关系？9）DeepStack 消融在 InfoVQA、DocVQA 上增益更大，为什么细粒度任务比一般分类更受益？10）256K 上下文与 1M 外推分别能支持多长的视频/文档，长上下文还存在哪些成本与评测陷阱？11）MoE 的 235B-A22B 与 30B-A3B 在显存、延迟、容量和部署复杂度上如何权衡？12）如果要复现 Qwen3-VL 的一个子系统（如 DeepStack 或文本时间戳），你会设计什么对照实验来验证其独立贡献，如何避免把数据和规模收益误归因于结构？

## 官方资源

- [官方代码（QwenLM/Qwen3-VL）](https://github.com/QwenLM/Qwen3-VL)
- [官方 cookbooks](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)
- [官方权重（Qwen3-VL-8B-Instruct）](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)

## 学习仓库与补充资料

- [Qwen3-VL 官方示例](https://github.com/QwenLM/Qwen3-VL)
- [Qwen3-VL 官方 cookbooks](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks)

## 读完要能回答

1. interleaved-MRoPE 如何同时建模空间和时间位置？
2. DeepStack 为什么要融合 ViT 的多层特征？
3. 256K 上下文窗口对图像/视频/文档有什么意义？
4. instruct 和 thinking 模式分别适合什么任务？
5. dense 和 MoE 版本如何选择？

## 机制实验（本地可跑）

在 5090 上跑 Qwen3-VL-4B/8B Instruct，测试多图、长文档和视频；比较 instruct 与 thinking 模式的准确率、token 延迟和显存。若显存不足，优先尝试量化版本。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：47 · Qwen2.5-VL](../47-qwen2.5-vl/README.md) · [下一站：49 · InternVL →](../49-internvl/README.md)
