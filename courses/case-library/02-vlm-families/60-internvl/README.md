# 60 · InternVL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks**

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

InternVL 把视觉编码器放大到 6B 级别，并系统研究视觉基础模型与语言模型的对齐。它的问题意识和数据/训练配方值得读。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

InternVL 关注一个朴素的问题：多模态模型的视觉一侧是否也该像语言模型一样“做大”？CLIP 用图文对比学习做对齐，BLIP-2 用 Q-Former 把图像压成少量 query，LLaVA 用 MLP 把全部视觉 token 投进 LLM。InternVL 的代表性路线是把视觉编码器扩展到 6B 级别，再用可学习 query 式连接器与语言模型对齐，并在 OCR、图表、文档等任务上体现高分辨率细节的价值。

读这课要能回答：为什么放大视觉编码器；视觉编码器与 LLM 如何对齐；OCR/图表优势来自哪里；与 CLIP、BLIP-2、LLaVA 的训练目标有何不同；大视觉编码器的推理成本如何控制。机制实验不复现 6B 模型，而是用小 CNN 模拟“宽度缩放”，用可学习 query 模拟“视觉-语言对齐”，在 CIFAR 子集上观察参数增长与准确率的关系。

## 2. 前置知识

需要知道卷积、批归一化与 ReLU；注意力的 Query/Key/Value、自注意力与交叉注意力；残差连接和 LayerNorm；分类网络与交叉熵；张量形状约定 $(B,N,D)$；训练集/测试集、过拟合和参数量。数学上先理解 $\mathrm{Attn}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})V$：$Q$、$K$、$V$ 是维度相同的矩阵，softmax 按行归一化，输出是 $V$ 的加权和。LayerNorm 则对每个 token 的特征维做归一化，稳定训练。

## 3. 核心概念与公式

图像经视觉编码器变成 $N$ 个 $D$ 维 token，记 $X\in\mathbb{R}^{N\times D}$。本课 CNN 的宽度 $w$ 决定通道数，最终 $D=4w$；三层卷积（两次 $\mathrm{stride}=2$、一次 $\mathrm{stride}=1$）后特征图为 $8\times8$，故 $N=64$。

连接器有 $q=8$ 个可学习 query，记 $Q_0\in\mathbb{R}^{q\times D}$。先做 query 自注意力，让不同 query 相互协调：$Q_1=Q_0+\mathrm{MHA}(\mathrm{LN}(Q_0),\mathrm{LN}(Q_0),\mathrm{LN}(Q_0))$。再让 query 读取图像 token：$Q_2=Q_1+\mathrm{MHA}(\mathrm{LN}(Q_1),X,X)$。最后前馈：$Q_3=Q_2+\mathrm{MLP}(\mathrm{LN}(Q_2))$。其中 MHA 是带残差接口的多头注意力，LN 是 LayerNorm；$Q_2$、$Q_3$ 的形状都是 $(B,q,D)$。池化 $z=(1/q)\sum_i Q_3[i]$ 得 $(B,D)$，再过 LayerNorm 与线性分类头输出 $(B,10)$。

query 相当于“固定的读取槽”：通过交叉注意力从 64 个图像 token 中抽取信息。$q$ 越少，交给下游 LLM 的 token 越少，上下文和显存越省，但也可能丢失细节。这与 Q-Former、Perceiver Resampler 同源，区别在于 InternVL 把视觉编码器本身也做得很大。

## 4. 模型结构 / 算法流程与数据流

`core.py` 的结构分三层：

- $\mathrm{InternVisionEncoder}(\mathrm{width})$：$\mathrm{Conv2d}(3,w,3,\mathrm{s2})\to\mathrm{BN}\to\mathrm{ReLU}$；$\mathrm{Conv2d}(w,2w,3,\mathrm{s2})\to\mathrm{BN}\to\mathrm{ReLU}$；$\mathrm{Conv2d}(2w,4w,3,\mathrm{s1})$。输入 $(B,3,32,32)$，中间特征依次为 $(B,w,16,16)$、$(B,2w,8,8)$、$(B,4w,8,8)$，flatten(2).transpose(1,2) 后得到 $(B,64,4w)$。
- $\mathrm{QLLaMAAligner}(\mathrm{d\_model}=4w,\mathrm{n\_heads}=4,\mathrm{num\_queries}=8)$：query_tokens 形状 $(1,q,D)$，expand 成 $(B,q,D)$；query 自注意力、query 对图像的交叉注意力、FFN 都带残差和 Pre-LN；输出 $(B,q,D)$。
- MiniInternVL：image_encoder $\to$ aligner $\to$ 对 query 求平均 $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(D,10)$。输入 $(B,3,32,32)$，输出 logits $(B,10)$。

参数量随宽度增长：$\mathrm{width}=16$ 时 75,210，$\mathrm{width}=32$ 时 294,794，约 4 倍。原因是卷积通道和线性层维度都按 $w$ 放大；本课用两层 stride-2 固定了 token 数 64，而真实 InternVL 处理动态分辨率时，token 数会随分辨率增长。

## 5. 训练目标与推理流程

本课做图像分类，用交叉熵：$L=-1/B\cdot\sum_b\log p(y_b\mid x_b)$，其中 $p=\mathrm{softmax}(\mathrm{logits})$。`run.py` 的 train_one 分别对 $\mathrm{width}=16$ 和 $\mathrm{width}=32$ 训练 12 个 epoch，batch=64，AdamW，lr=2e-3，weight_decay=1e-4，随机种子 1337；evaluate 在 512 张测试图上算平均 loss 与 top-1 准确率（argmax 与标签比较）。

论文中的 InternVL 不是分类，而是自回归生成：对齐阶段训练视觉编码器/连接器，使 LLM 能根据图像回答或续写；指令微调阶段再做多任务 SFT。其目标可理解为在图文序列上最大化正确回答 token 的对数似然。推理时先把图像编码成视觉 token，经连接器映射到 LLM 的表示空间，再与文本 token 拼接，由 LLM 逐 token 生成；视觉 token 数是延迟与显存的主要来源，常通过分辨率控制、token 压缩、量化和 KV cache 管理来控制成本。本课只有 2048 张 CIFAR 图，结论仅用于说明接口与容量—数据匹配问题。另外，原论文的视觉编码器并非与 LLM 同时从零训练，而是先在大规模图像或图文数据上把视觉基础模型训好，再做对齐与指令微调；这也解释了为什么小数据从零训练难以复现缩放收益。

## 6. 关键设计取舍与常见误区

第一，“视觉编码器越大越好”不成立。容量越大，需要的预训练数据和计算越多。本课 $\mathrm{width}$ 从 16 增到 32，参数约 4 倍，但 test_acc 从 0.3828 降到 0.3672，这是小数据下的过拟合/优化不足信号，不能外推为“真实 InternVL 放大无用”；论文的 6B 编码器依赖大规模视觉数据。实验中两个宽度共享数据、优化器和训练轮数，只有宽度变化，这是受控对照；但单次随机种子、2048 张图的结果仍不能排除方差与超参数影响。

第二，连接器不是可有可无的投影层。MLP projector 保留较多 token，Q-Former/Resampler/QLLaMA 式 query 连接器输出固定数量，节省 LLM 上下文；压缩越强，越需要数据与对齐目标防止信息丢失。query 数量、层数和注意力头数都会影响表达力与计算量。

第三，OCR/图表优势不是一个模块单独带来的，而是高分辨率输入、强视觉编码器、相关数据与训练目标共同作用；本课的 $32\times32$ 小图和分类头无法验证 OCR 优势。

第四，成本核算要完整：自注意力随序列长度平方增长，交叉注意力随 $q\times N$ 增长；视觉侧放大后，编码器计算、显存和送入 LLM 的 token 数都要计入。

## 7. 与本课机制实验的对应

`impl/core.py` 中，InternVisionEncoder 对应视觉编码器缩放，QLLaMAAligner 对应视觉-语言对齐与压缩，MiniInternVL 把二者接上分类头。`impl/run.py` 的 train_one 对两个 $\mathrm{width}$ 做同一套训练与评估，evaluate 返回平均 loss 与准确率。

本地 results.md 的结果：$\mathrm{width}=16$ 参数 75,210，test_acc=0.3828，test_loss=1.6593；$\mathrm{width}=32$ 参数 294,794，test_acc=0.3672，test_loss=1.7578。注意同一进程内第一次训练承担 CUDA/内核初始化开销，报告中的 17.19s 与 1.79s 不能直接比较速度；参数量与准确率才是本实验的对照量。可进一步做消融：改变 $\mathrm{num\_queries}$（4/8/16）、冻结视觉编码器只训练对齐器、减少训练数据，观察容量与数据关系是否复现；若把宽度与数据量交叉做 $2\times2$ 对照，更能区分数据不足与优化困难。

## 8. 自测与论文阅读提示

自测：1）为什么 InternVL 要放大视觉编码器，代价是什么？2）$q$ 个 query 如何减少 LLM 上下文？3）$\mathrm{width}=32$ 为什么没有更好？4）aligner 与 projector 的区别？5）输入 $448\times448$ 时，token 数如何估算？

阅读论文时先看摘要与引言，把握“视觉基础模型缩放+对齐”的主线；再读方法与数据/训练阶段、连接器结构；最后看 OCR/图表评测与消融。注意论文的实验规模与训练设置和本课 toy 实验不可直接比较，也不要把本课结果说成论文结论。论文页面：https://arxiv.org/abs/2312.14238

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks
- 作者：Zhe Chen 等（OpenGVLab / Shanghai AI Laboratory）
- 发表：CVPR 2024 (Oral)（2024）
- arXiv：<https://arxiv.org/abs/2312.14238>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

大语言模型在 2023 年前后进入百亿、千亿参数阶段，但多模态模型里的视觉编码器大多仍停留在亿级到十亿级参数，视觉侧的能力进步明显落后于语言侧。既有视觉-语言大模型常用 Q-Former 或线性层这类轻量“胶水”把视觉特征接到 LLM 上，论文指出这带来三个问题：视觉编码器与 LLM 的参数规模不匹配，视觉表示与语言模型的表示不一致，以及随机初始化的轻量连接层难以承担复杂的跨模态交互。另一方面，互联网上存在数十亿级但噪声很大的图文对，高质量标注数据稀缺，如何在大规模噪声数据上稳定训练并对齐两个大模型，是另一个核心问题。InternVL 要回答的是：能否把视觉编码器本身放大到 6B，并设计一个参数规模可比的“语言中间件”来连接、组织视觉表示与 LLM，使同一套视觉基础模型既能作为感知骨干，也能完成零样本分类、图文检索、图像描述和多模态对话？

### 2. 核心贡献

论文的贡献可以概括为三点。第一，提出 InternVL：视觉编码器 InternViT-6B 与 8B 的语言中间件 QLLaMA 组合，让视觉与语言两侧的参数规模大致对齐；QLLaMA 从多语言 LLaMA 初始化，额外加入 96 个可学习 query 和交叉注意力层，既能为对比学习提供文本表示，也能把视觉 token 转成 LLM 可读的表示。第二，提出渐进式视觉-语言对齐策略：先在网络规模的噪声图文对上做对比学习（InternVL-C），再在高质量数据上做生成式学习（InternVL-G），最后做监督微调形成对话系统（InternVL-Chat）。第三，证明“放大视觉基础模型并对齐语言模型”这一路线的有效性：模型在 32 个通用视觉-语言基准上取得领先，视觉编码器可单独作为感知骨干使用，也可以按固定中间件或完整 InternVL 两种方式接入对话 LLM。

### 3. 方法与结构

InternViT-6B 采用普通 ViT，经超参数搜索后确定为宽度 3200、深度 48、MLP 维 12800、25 个注意力头、约 5.9B 参数。QLLaMA 约 8B，权重由多语言 LLaMA 初始化；在 LLaMA 的层中加入交叉注意力，并以 96 个随机初始化的可学习 query 作为视觉信息的“读取槽”，新增参数约 1B。图像经 InternViT 得到视觉表示 $F \in \mathbb{R}^{N \times D}$，其中 $N=(H/14)\cdot(W/14)$。在对比模式下，视觉全局特征由视觉特征的注意力池化或 QLLaMA 的 query 特征得到，文本特征取 QLLaMA 的 [EOS] 位置，使用标准图文对比损失：

$$ \mathcal{L}_{\text{con}} = -\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(\operatorname{sim}(I_i,T_i)/\tau)}{\sum_{j=1}^{B}\exp(\operatorname{sim}(I_i,T_j)/\tau)} $$

其中 $\operatorname{sim}$ 是归一化特征的余弦相似度，$\tau$ 是温度系数，$j$ 覆盖同一批中的负样本。在生成模式下，96 个 query 经 QLLaMA 重组视觉信息后充当“前缀”，后续文本 token 由 QLLaMA 自回归生成，目标是对数似然 $-\sum_t \log p(y_t \mid y_{<t}, x)$。纯视觉使用时则直接取 InternViT 的特征图或全局池化特征接分类、分割或检索头。数据流是：图像进入 InternViT-6B 得到视觉 token 或特征，经 QLLaMA 的 query 与交叉注意力映射到语言表示空间，再由 QLLaMA 或下游 LLM 继续生成；训练时同一条视觉主干在不同阶段分别以对比损失和生成损失被优化。

### 4. 数据、训练与实验设置

论文按三个阶段组织训练数据。对比学习阶段从 LAION-en、LAION-COCO、COYO、CC12M、CC3M、SBU、Wukong 和 LAION-multi 等来源收集 6.03B 原始图文对，经清洗后保留约 4.98B；生成学习阶段进一步缩小到约 1.03B 的高质量数据。监督微调阶段使用图像描述、VQA、OCR、grounding 和多模态对话等数据，例如论文表格列出的 caption 数据 588K、VQA 数据 1.1M、OCR 数据 294K。训练设置上，论文先用大规模对比学习训练视觉编码器与 QLLaMA，再做生成训练，最后做指令微调；InternViT-6B 的结构选择则先在一个 100M 的 LAION-en 子集上训练并比较吞吐、稳定性和对比准确率。评测覆盖 32 个通用视觉-语言任务，包括 ImageNet 分类及其变体、ADE20K 分割、Kinetics 视频分类、Flickr30K 和 COCO 图文检索、MSR-VTT 视频检索、COCO/Flickr30K/NoCaps 图像描述，以及 MME、POPE 和 Tiny LVLM 等对话评测。对比对象包括 CLIP、OpenCLIP、EVA、ViT-22B、Flamingo、BLIP-2 等。

### 5. 主要结果与证据

摘要和实验部分给出的总体结论是：InternVL 在 32 个通用视觉-语言基准上达到当时的最优水平，覆盖视觉感知、零样本图像/视频分类与检索，以及多模态对话。作为视觉骨干，InternViT-6B 的线性探测 ImageNet 结果显著优于此前的方法，论文把它定位为 ViT-22B 的可替代方案。对比模型 InternVL-C 在官方模型卡上报告 ImageNet-1K 零样本分类 83.2、ObjectNet 80.6；在中文 Flickr30K-CN、COCO-CN 等跨语言检索上也报告了领先结果。对话部分，InternVL-Chat 既可以只使用 InternViT-6B 加轻量连接层，也可以使用完整的 InternVL，论文用 MME、POPE、Tiny LVLM 等评测说明完整组合更有利于多模态对话。消融方面，论文比较了不同深度、头维和 MLP 比的 InternViT 配置，发现同参数下这些超参数对精度影响较小，因此优先选择吞吐和稳定性更好的折中配置；同时论文强调 QLLaMA 的 8B 参数量约为 Q-Former 的 42 倍，8B 中间件即使冻结 LLM 也能支撑对话任务。渐进式对齐的三阶段设计是支持这些结果的关键：第一阶段用海量噪声数据获得可扩展的视觉-语言表示，第二阶段用精炼数据获得生成能力，第三阶段才进入指令跟随。

### 6. 局限与影响

局限方面：第一，InternViT-6B 加 QLLaMA-8B 的规模带来很高的训练和推理成本，虽然原始视觉编码器仍可单独复用，但完整模型很难在资源有限的环境中部署。第二，96 个 query 是固定的信息瓶颈，在 OCR、图表、含大量小目标或细节密集的任务上可能丢失信息；论文自身也指出轻量连接器的对齐能力不足，而 QLLaMA 的代价是参数和计算。第三，训练依赖数十亿级网络图文对，数据清洗、过滤和版权合规成本很高，数据质量会直接影响对齐稳定性。第四，论文主要评估学术基准、单图场景和对比/生成/对话能力，对高分辨率输入、多图、视频、长上下文、多语言指令跟随和可信度的系统验证不足；多模态对齐仍以英文和中文数据为主。第五，论文采用渐进式对比与生成训练，缺少后续工作中常见的偏好优化和强化学习，因此推理与复杂问题求解能力有限。影响方面，InternVL 确立了“放大视觉编码器并在视觉基础模型层面与 LLM 对齐”的路线，展示了大规模视觉基础模型作为可复用视觉骨干、接入不同 LLM 的价值，也把 QLLaMA 式 query 中间件和渐进对齐带入后续研究视野。后续 InternVL 1.5 将其改为更轻的 MLP 投影和动态高分辨率，2.0 之后加入多图/视频、MPO、原生多模态预训练和测试时缩放；这些工作都可以看作是在回应 1.0 在分辨率、OCR、推理和效率上的不足。

### 7. 阅读路线与思考题

建议按“摘要与引言、方法与对齐策略、训练数据与三阶段、实验表格、结论”的顺序阅读，重点对照图 3 的训练流程和表 2 的数据在三个阶段的去留，再回看消融。思考题：(1) 为什么论文认为把视觉编码器放大到 6B 与语言模型对齐是有必要的？视觉侧的放大和语言侧的放大有什么不同？(2) QLLaMA 相对 Q-Former 与线性投影层多了哪些结构？96 个 query 的信息瓶颈会怎样影响细粒度任务？(3) 为什么先做大规模对比学习、再做小规模生成学习？两个阶段分别利用了数据的什么性质？(4) InternVL-C 与 InternVL-G 的区别是什么？它们共享哪些模块？(5) InternViT-6B 作为独立视觉骨干的收益能说明什么？有哪些证据支持“可复用的视觉基础模型”？(6) 如果只允许保留一个设计，你会保留视觉编码器放大还是语言中间件？为什么？该文的哪些问题可以在后续 InternVL 1.5 的设计中找到回应？

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)

## 学习仓库与补充资料

- [InternVL 官方 README 与训练配置](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. InternVL 为什么把视觉编码器做到 6B？缩放视觉侧有什么收益和代价？
2. 视觉编码器和 LLM 如何对齐？
3. InternVL 在 OCR、图表和文档任务上的优势来自哪里？
4. 与 CLIP、BLIP-2、LLaVA 相比，它的训练目标是什么？
5. 大视觉编码器的推理成本如何控制？

## 机制实验（本地可跑）

加载 InternVL-Chat 初代或 1.5 版本，做 OCR/VQA 推理；用 20-30 张图记录显存占用和响应时间。重点阅读官方 README 中数据与训练阶段的说明。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：59 · Qwen3-VL](../59-qwen3-vl/README.md) · [下一站：61 · InternVL 1.5 →](../61-internvl-1.5/README.md)
