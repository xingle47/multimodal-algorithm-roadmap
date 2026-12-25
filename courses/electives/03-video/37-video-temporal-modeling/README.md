# 37 · 视频时序建模：Tubelet、时空 Attention、VideoMAE

> V · 视频（选修）　｜　选修　｜　主论文：**VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training**

> **提示**：先用合成运动视频验证时序结构，再上真实视频；不要只看单帧准确率。

## 先修

09 · 视觉自监督：对比学习与掩码建模、08 · ViT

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

视频不是“多帧图像分类”。时间因果、运动、长短期依赖、采样 FPS 和 token 数都决定模型能不能看懂“发生了什么”。VideoMAE 的 tube masking 也是理解视频自监督和高压缩率预训练的入口。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

视频理解不是“把每一帧当独立图像分类”：模型要知道物体怎么动、动作的先后、长短期依赖，还要在有限算力下处理大量时空 token。本课围绕三个机制：tubelet 嵌入（把连续若干帧的局部 patch 当成一个 3D token）、时空注意力（joint、divided、factorized 等不同分解方式的成本/效果）、VideoMAE 的 tube masking（沿整个时间轴遮住同一空间区域，迫使模型利用时间信息）。机制实验用合成的“移动小方块/方向/速度”视频，对比帧平均、时间卷积、joint attention、divided attention 四种时序聚合，并做 mask ratio 消融；还实现一个简化 VideoMAE，检查 masked reconstruction 与线性探针。

## 2. 前置知识

需要 ViT：把图像切成 patch、线性/卷积 patch embedding、位置编码、多头自注意力；需要 MAE：随机 mask token、只编码可见 token、解码器重建被 mask 像素、loss 只算 masked 位置；需要 Transformer 的 $Q/K/V$ 形状和 $\mathcal{O}(N^2)$ 注意力复杂度；需要 3D 卷积和 1D 时间卷积的直觉；需要理解分类交叉熵、MSE 和线性探针。还应知道视频的基本维度 $(B,C,T,H,W)$ 及帧率、采样帧数的含义。

## 3. 核心概念与公式

视频 $X\in\mathbb{R}^{B\times C\times T\times H\times W}$。tubelet 嵌入用一个 3D 卷积，kernel 和 stride 都是 $(K_T,P_S,P_S)$，得到 token 数

$$
N=(T/K_T)\cdot(H/P_S)\cdot(W/P_S),
$$

每个 token 的维度是 $C\cdot K_T\cdot P_S^2$。实验常量：$T=6$、$H=W=16$、$C=1$、$K_T=2$、$P_S=4$，因此时间组 $\mathrm{TG}=3$、每帧空间 patch 数 $P=16$、$N=3\times16=48$、$\mathrm{PATCH\_DIM}=2\times4\times4=32$。位置编码分两部分：空间位置（16 个 patch）在时间上共享，时间位置（3 个时间组）在空间上共享；`add_st_positions` 把 $(B,\mathrm{TG}\times P,D)$ reshape 成 $(B,\mathrm{TG},P,D)$，再加 `spatial` 和 `temporal`。

注意力关注全部 $N$ 个 token 时，分数矩阵是 $(B,H,N,N)$，复杂度 $\mathcal{O}(N^2D)$。divided space-time attention 把注意力拆成时间注意力和空间注意力：先在每个空间 patch 的 $\mathrm{TG}$ 个时间 token 之间做注意力（复杂度约 $\mathcal{O}(\mathrm{TG}^2\cdot P)$），再在每个时间组的 $P$ 个空间 patch 之间做注意力（约 $\mathcal{O}(P^2\cdot\mathrm{TG})$）；总自由度仍覆盖时空，但避免了同时对所有 $(\mathrm{TG}\cdot P)^2$ 对计算。ViViT 还讨论 factorized 等变体，用更多分解降低计算。帧平均基线则对每个空间 patch 在时间上取平均：

$$
\bar{x}_p=\frac{1}{T}\sum_t x_{t,p},
$$

这能保留“有没有物体”，却丢掉了方向、速度和顺序；时间卷积在时间轴使用局部核（如 kernel=3），能建模短程运动；注意力可以建模更长程的时空关系。

VideoMAE 的 tube masking：先在空间上随机选一部分 tube（同一空间 patch 跨所有时间组），整条 tube 的所有时间 token 一起遮掉；只把可见 token 送给 encoder，decoder 在完整序列上重建被 mask 的像素块，损失只在被 mask 位置计算：

$$
L=\frac{1}{|M|}\sum_{i\in M}\|\hat{x}_i-x_i\|^2.
$$

为什么用 tube 而不是随机帧：如果只遮某些帧，模型可从相邻帧的同一空间位置直接“抄”到内容，几乎不需要时间推理；tube masking 让同一空间位置在所有帧都不可见，模型必须利用其他空间位置和时间上下文，才能重建被遮的时空块。这与视频的高冗余、高压缩率特性配合，使 MAE 在高 mask ratio 下仍能学到运动/对应关系。

## 4. 模型结构 / 算法流程与数据流

`make_video_dataset` 生成 $(N,1,6,16,16)$ 的视频：$3\times3$ 小方块按 4 个方向、2 个速度移动，标签是方向$\times$速度的 8 类；帧上加高斯噪声。`patchify` 把视频变成 $(B,48,32)$ 的 tubelet 像素块。`FrameAverageClassifier` 用逐帧 2D patch 卷积，加时空位置编码，在时间维 mean，再分类；`TemporalConvClassifier` 逐帧 patch 后沿时间做 `Conv1d`（kernel=3），再 mean；`JointAttentionClassifier` 用 `Conv3d` tubelet 嵌入，`AttentionBlock` 两次，对全部 48 个 token 做联合注意力，最后 mean；`DividedAttentionClassifier` 先做 temporal attention（每个空间 patch 的 3 个时间组），再做 spatial attention（每个时间组的 16 个 patch）。`AttentionBlock` 是 pre-norm 自注意力 + FFN，输入输出 $(B,N,D)$；`MaskedAutoencoder` 用线性层嵌入 tubelet，只编码可见 token，用 mask_token 填充完整序列，再由一层 Transformer decoder 重建像素块，`head` 输出 $\mathrm{PATCH\_DIM}$；`features` 对完整视频编码后均池化；`linear_probe_accuracy` 在冻结特征上训练线性分类器。

## 5. 训练目标与推理流程

四个分类器用监督交叉熵训练；结果：`frame_avg` 参数 5,160、测试准确率 0.1328；`temporal_conv` 参数 8,264、0.9062；`joint_attn` 参数 18,920、0.9688；`divided_attn` 参数 18,920、1.0000。帧平均几乎不能区分方向/速度，时间卷积能显著提升，注意力进一步提升；在这个 toy 任务上 divided attention 与 joint attention 参数相同，但 divided 的注意力计算更省，结果在这组设置下不差于 joint。MAE 训练后按 mask ratio 评估：0.25 时保留 12 个 tube、`recon_mse=0.0556`、`linear_probe_acc=0.1484`；0.50 时保留 8 个、0.0564、0.1641；0.75 时保留 4 个、0.0575、0.1719。mask 越多，重建误差略升，但线性探针在本 toy 上反而略升；线性探针准确率整体很低，说明小模型/少数据的 MAE 尚未学出好的动作特征，不能把 toy mask ratio 趋势当作通用规律。`masked_recon_mse` 用固定随机种子，保证不同模型/配置的 mask 可比。

VideoMAE 的推理/评估通常是：预训练 stage 用高 mask ratio 做重建；下游 stage 冻结 encoder 做线性探针，或微调整个模型做分类/检测/定位。`features` 不 mask 地编码全视频，输出时间-空间均值池化后的 (B,D) 特征；线性探针只训练一个线性头。官方 VideoMAE 在真实视频上做预训练后再迁移，本课只验证 tube 嵌入、masking 和重建链路。

## 6. 关键设计取舍与常见误区

第一，tubelet 把时间局部块压成一个 token，减少 token 数、让 3D 卷积直接看到短程运动；代价是时间分辨率降到 $K_T$ 的粒度，快速动作可能被平均掉。第二，joint attention 能建模任意时空 token 对，但复杂度 $\mathcal{O}(N^2)$；divided/factorized 用分解降低复杂度，便于长视频和高分辨率，但可能损失细粒度的空间-时间联合交互；选型要看数据和算力。第三，帧平均是强基线但会破坏顺序信息，不能因为它“简单”就忽略方向/速度；时间卷积能抓局部运动，但感受野受 kernel 限制。第四，视频 MAE 的 tube masking 与图像 MAE 的随机 patch masking 不同：图像没有时间冗余，而视频若随机遮帧会留下捷径；tube 让同一空间位置在整个时间跨度不可见，逼模型利用时空上下文。第五，mask ratio 不是越大越好：太高会让重建任务欠定、太低会让任务太易；重建难度和编码器容量要平衡。第六，帧采样率/帧数决定时间感受野与 token 量：采样太稀会漏掉快动作，采样太密则 N 增大、成本上升；帧数增加并不自动带来更好理解。第七，SlowFast 的双路径分别用低帧率高分辨率（空间细节）和高帧率低分辨率（运动细节），体现时间/空间分辨率的权衡（本课未实现，但它是理解视频建模的对照）。第八，分类、检测、时序定位的评价不同：分类看 top-1，检测看 mAP，定位看时间 IoU；误差分析也要区分静态外观、运动方向、遮挡和镜头切换。第九，本课合成视频、小模型和线性探针只验证机制，不是 VideoMAE 论文的复现，也不应宣称 SOTA。

## 7. 与本课机制实验的对应

`patchify` 实现 tubelet 切分；`add_st_positions` 实现空间/时间位置编码；`AttentionBlock` 是时空注意力的基本单元；四个 `*Classifier` 对应帧平均、时间卷积、joint 和 divided 四种聚合；`MaskedAutoencoder` 实现 tube masking、只编码可见 token、mask token 重建；`masked_recon_mse` 和 `linear_probe_accuracy` 分别评估重建和冻结特征。`impl/results.md` 的结果：train video=$(512,1,6,16,16)$、labels=$(512,)$、classes=8、`patches_per_frame_group=16`；四个分类器的参数/准确率分别为 frame_avg 5,160/0.1328、temporal_conv 8,264/0.9062、joint_attn 18,920/0.9688、divided_attn 18,920/1.0000；mask_ratio 0.25/0.50/0.75 时 kept_tubes 分别为 12/8/4，recon_mse=0.0556/0.0564/0.0575，linear_probe_acc=0.1484/0.1641/0.1719。这些数字验证了“帧平均会丢时序、时间卷积和注意力能利用运动、tube 越多重建越容易但探针不必然更好”；与论文差异见 `impl/README.md`：这里是合成视频和最小实验，模型、数据、训练远小于 VideoMAE，不能当作论文复现或 SOTA。

## 8. 自测与论文阅读提示

合上讲义回答 README 的六个问题：3D patch/tubelet 比逐帧 2D patch 多了什么时间信息；joint、divided、factorized attention 的成本差异；视频 MAE 为什么需要 tube masking、随机帧和时空块 mask 的区别；帧采样率/帧数和时间感受野的权衡；SlowFast 双路径分别关注什么；视频分类/检测/时序定位的指标和误差分析差异。阅读《VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training》（arXiv:2203.12602），重点看 tube masking、极端 mask ratio、数据效率与重建目标；再读 TimeSformer（arXiv:2102.05095）、ViViT（arXiv:2103.15691）、Video Swin（arXiv:2106.13230）和 SlowFast（arXiv:1812.03982）理解时空注意力的不同分解。建议做三个消融：把 tube masking 换成随机帧 mask，比较重建与线性探针；改变 tubelet 的 $K_T/P_S$；在测试时改变采样帧数，观察方向/速度分类的变化。自测时请能写出 `patchify` 的形状变换，并解释为什么 `masked_recon_mse` 要固定 mask 随机种子。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training
- 作者：Zhan Tong, Yibing Song, Jue Wang, Limin Wang
- 发表：NeurIPS 2022（2022）
- arXiv：<https://arxiv.org/abs/2203.12602>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only video-temporal-modeling --papers`）

### 1. 研究背景与问题

视频理解不能把每一帧当作独立的图像分类：模型需要识别运动方向、速度、动作先后以及更长程的时空依赖，同时又要控制大量时空 token 带来的计算量。Transformer 用于视频时，常见做法是把视频切成时空 tubelet 再做注意力；但视频自监督预训练长期依赖超大规模数据集或对比学习，在数千到数万段视频的小数据集上从头训练视频 Transformer 很困难。图像领域的 MAE 已经表明，随机遮住大部分 patch 再重建可以学到强表示；然而直接把这套方法搬到视频会遇到“时间冗余”问题：相邻帧高度相似，如果按随机 patch 或按整帧遮挡，模型可以从相邻帧的同一空间位置直接“抄”到被遮内容，几乎不需要进行时间推理，masked modeling 就退化成低层次复制。

因此，VideoMAE 要回答的是：能否为视频设计一种自监督任务，使 masked reconstruction 保持足够难度，从而只靠视频数据本身、不需要额外数据，也能高效学习视频 Transformer？在视频冗余远高于图像的情况下，掩码比例应该多高、用什么掩码形状、编码器和解码器如何分工？另外，数据规模和领域差异对自监督视频预训练有多大影响，小数据集是否真的可行？

### 2. 核心贡献

第一，论文提出 VideoMAE：把图像的掩码自编码器扩展为视频自监督预训练，采用视频专用的“tube masking”（管状掩码）和极高的掩码比例（90% 至 95%），并配合三维 tubelet 嵌入、非对称编码器-解码器和普通 ViT 主干。tube masking 让同一个空间位置在所有时间帧上同时被遮住，切断从相邻帧复制内容的捷径，迫使模型利用其它空间位置和时间上下文进行推理。第二，论文通过系统消融给出三条结论：一是极高掩码比例在视频上不仅可行，而且往往优于图像 MAE 的 75%；二是 VideoMAE 在非常小的数据集（约 3k 至 4k 段视频，如 HMDB51）上无需额外数据也能学到有效表示；三是自监督视频预训练中数据质量比数据量更重要，预训练域与目标域之间的 domain shift 是关键问题。第三，论文在 Kinetics-400、Something-Something V2、UCF101、HMDB51 和 AVA 上验证：普通 ViT 不使用额外数据时即可达到有竞争力的动作识别和动作检测结果，并在若干基准上超过依赖 JFT、HowTo100M 等额外数据的对比方法；同时报告了预训练时间效率、线性探针和不同骨干/帧数的扩展结果。

### 3. 方法与结构

输入视频可写成 $X\in\mathbb{R}^{T\times H\times W\times 3}$。VideoMAE 先按时间步长 $\tau$ 对连续帧做下采样，再对采样后的 $T$ 帧应用尺寸为 $(2,16,16)$、步长也为 $(2,16,16)$ 的三维卷积做 cube embedding：每一个 $2\times16\times16$ 的时空小块被映射成一个 token。于是 token 数为

$$
N=\frac{T}{2}\cdot\frac{H}{16}\cdot\frac{W}{16},
$$

单个 token 的输入维度是 $2\times16\times16\times3=1536$。以 16 帧 $224\times224$ 视频为例，$N=8\times14\times14=1568$。时间下采样和 cube embedding 压缩了空间与时间维度，也减轻了视频冗余；其中 SSv2 的时间步长取 2、Kinetics-400 取 4，使下采样后的有效帧数都为 $T=16$。主干是普通 ViT，不使用 divides/factorized 注意力，而是在可见 token 上做联合时空自注意力，使任意两个时空 token 都能交互。

管状掩码是核心。设空间位置的二维网格为 $(x,y)$，掩码以概率 $\rho_{\mathrm{mask}}$ 抽取空间位置，并对该位置在所有时间块上共享同一个遮挡决定：

$$
I[x,y,\cdot\in\Omega]\sim\operatorname{Bernoulli}(\rho_{\mathrm{mask}}),
$$

被选中的位置在所有帧上都被遮住。这不同于“随机 patch 掩码”（每帧独立选）和“帧掩码”（整帧遮掉）：后两者会留下相邻帧同一空间的可见对应块，模型可以局部复制；tube masking 让这种时间上的“抄写”失效，尤其对没有明显运动的区域，模型必须从更高层语义和其他空间上下文推断。默认掩码比例为 0.90，论文发现 0.90 至 0.95 都有优势；在 16 帧 ViT-B 的情况下，90% 掩码意味着编码器只看到约 157 个 token。

编码器只接收未遮住的可见 token，因此预训练时自注意力的二次复杂度主要落在约 10% 的 token 上而不在全部 1568 个 token 上；解码器是轻量 Transformer，默认 4 个 block，宽度是编码器的一半（例如 ViT-B 为 384 维），接收可见 token 与可学习的 mask token，再通过位置编码补回完整序列。解码器重建所有时空块，但损失只作用于被遮住的位置：

$$
L=\frac{1}{|\Omega|}\sum_{i\in\Omega}\bigl\|\hat{x}_i-x_i\bigr\|^2,
$$

其中 $\hat{x}_i$ 是重建的归一化 cube pixel，$x_i$ 是原像素；论文用 MSE 和归一化像素作为重建目标。可见 token 的编码器无需重建它们，解码器只在预训练时使用，下游微调时丢弃解码器。这种非对称设计既让编码器只处理少量 token，又让解码器负责较重的像素重建。下游评测时，先在无标签视频上预训练，再在目标数据集上微调；也可以冻结编码器提取特征做线性探针。线性探针与微调的差距可用来判断表示的线性可分性。

### 4. 数据、训练与实验设置

主要数据集为 Kinetics-400（约 240k 训练视频、20k 验证视频，400 类）、Something-Something V2（约 169k 训练、20k 验证，174 类，偏运动线索）、UCF101（约 9.5k 训练、3.5k 验证）、HMDB51（约 3.5k 训练、1.5k 验证）以及 AVA（约 211k 训练、57k 验证片段，做时空动作检测）。默认骨干是 16 帧、$224\times224$ 输入的 vanilla ViT-B；预训练用 mask ratio 0.90，默认 800 epoch，主结果表 6/7 中 SSv2 和 K400 分别使用 2400 与 1600 epoch，K400 还测试了更大 ViT-L、ViT-H 与 32 帧、更高输入分辨率。下游评测对 SSv2 用 TSN 均匀采样，对 K400 用稠密采样；推理协议为 SSv2 取 2 个 clip、每 clip 3 个 crop，K400 取 5 个 clip、每 clip 3 个 crop。AVA 用 mAP，分类用 Top-1/Top-5 准确率。

消融实验围绕设计展开：比较解码器深度（1、2、4、8 个 block）、掩码比例（从 75% 到 90% 等）、掩码策略（tube、random、frame）、重建目标（只重建中心帧、重建时间下采样后的 $T\times\tau$ 帧、从下采样帧重建 $2T\times\tau$ 帧）、损失函数（L1、MSE、smooth L1）、预训练数据集（ImageNet-1K 上的 ImageMAE、K400、SSv2 自监督）以及预训练策略（从头训练、ImageNet-21K 有监督预训练、在 ImageNet-21K 和 K400 上联合预训练等）；此外用小数据集实验比较从头训练、MoCo v3 对比学习和 VideoMAE 自监督。小数据集对比只在各数据集自身的训练集上做预训练，不引入额外数据，然后统一微调。

### 5. 主要结果与证据

主结果上，论文报告普通 ViT 不使用额外数据时可达到 Kinetics-400 87.4%、Something-Something V2 75.4%、UCF101 91.3%、HMDB51 62.6%；其中 87.4% 来自 ViT-H、32 帧和更大空间分辨率的组合，75.4% 来自 ViT-L、32 帧，91.3% 与 62.6% 来自 16 帧 ViT-B，具体骨干、帧数和预训练 epoch 见表 6、表 7。以 16 帧 ViT-B 为统一设置时，K400 达 81.5%、SSv2 达 69.7%；论文还指出无额外数据的 ViT-H VideoMAE 在 K400 上得到 86.6%，高于使用 JFT-300M 预训练的 ViViT-H（84.9%），即“不使用额外数据”也能超过依赖大规模外部数据的对比方法；在 SSv2 上，无额外数据的设置比此前依赖外部预训练、同输入分辨率的 SOTA 高约 5%。这些结果要按“骨干、帧数、分辨率、是否外部数据”四个变量分开读，不能把不同行的最高数字拼成同一个模型的成绩。

数据效率证据非常直接。在相同的数据集上只为预训练使用该数据集的无标签视频，再统一微调：Kinetics-400 上从头 68.8%、MoCo v3 74.2%、VideoMAE 80.0%；SSv2 上 32.6%、54.2%、69.6%；UCF101 上 51.4%、81.7%、91.3%；HMDB51 上 18.0%、39.2%、62.6%。数据越小，VideoMAE 相对从头训练和 MoCo v3 的优势越大；即使额外数据为零、HMDB51 只有约 3.5k 训练视频，也可得到 62.6% 的准确率。时间成本方面，SSv2 上 MoCo v3 训练 300 epoch 需 61.7 小时、微调 54.2%、线性探针 33.7%；VideoMAE 虽需 800 epoch，但每 epoch 只编码约 10% 的可见 token，预训练只用了 19.5 小时（约 3.2 倍加速），微调和线性探针分别为 69.6% 与 38.9%。线性探针仍明显低于微调，说明掩码重建学到的特征并非线性可分，需要微调适配；这也提示不能只看线性探针来否定预训练价值。

消融进一步支持设计选择：tube masking 在 90% 比例下优于随机掩码与帧掩码；把 tube mask 的比例从 75% 提高到 90%，SSv2 从 68.0% 升到 69.6%；解码器 4 个 block 平衡了精度与显存（1、2、4、8 层的 SSv2 约为 68.5、69.2、69.6、69.3），而浅层解码器重建能力不足；MSE 损失优于 L1 和 smooth L1；只重建中心帧会显著降低结果，重建下采样后的输入帧通常最好；在同一数据集上自监督预训练优于用 ImageNet-21K 或 ImageMAE 初始化；但把 K400 预训练模型迁移到 SSv2 时反而不如直接在 SSv2 上预训练，说明预训练域与目标域的 domain shift 确实会限制迁移。AVA 迁移中，K400 预训练的 ViT-B 得到 26.7 mAP，ViT-H 得到 39.5 mAP；如果把 ViT-B 先在带标签的 K400 上微调，再迁移到 AVA，mAP 可从 26.7 提升到约 31.8，说明分类标签微调能进一步改善检测。

### 6. 局限与影响

论文在“Future work”中明确指出，VideoMAE 只使用 RGB 视频流，没有利用视频中天然存在的音频和文本流，而它们可能提供更丰富的自监督信号；后续可以尝试更大规模网页视频、更大模型（如 ViT-G）、更高输入分辨率（如 $384\times384$）以及多模态联合预训练。其次，方法仍依赖预训练数据与目标数据的领域匹配：从 K400 迁移到 SSv2 的效果不如在 SSv2 上预训练，说明“数据质量/相关性比数据量更重要”，在真实部署中需要为目标领域准备高质量视频，而不只是堆数据。第三，极高掩码比例虽然降低了编码器的 token 数，但需要更长的预训练（默认 800 epoch，主结果甚至 1600 至 2400 epoch）；解码器重建全序列也有成本，联合时空注意力的复杂度仍随 token 数的平方增长，只是在 90% 掩码下可见 token 很少。第四，下游主要在分类和 AVA 动作检测上验证，且以微调为主；线性探针结果较低，冻结特征的直接可用性有限，也没有覆盖时序动作定位、密集描述、长视频理解等更广任务。第五，重建目标仍是像素空间的归一化 MSE，偏向低层外观，是否能捕获高层的语义、因果和长程运动，需要更强的下游任务和更大规模实验来验证；训练与部署的 GPU/能耗成本（论文在 broader impact 中也提到碳排放）以及对视频隐私、监控用途的社会风险也不可忽视。

影响方面，VideoMAE 把 masked autoencoding 成功移植到视频，并用“tube masking + 极高掩码比例 + 非对称编码器-解码器”给出了可复制的配方；它推动视频自监督从大规模对比学习转向对数据更友好的掩码建模，并影响了后续的视频基础模型、VideoMAE V2 与多模态视频预训练。课程标题中的 tubelet 与时空注意力设计来自视频 Transformer 这一脉络；本文使用的是 cube embedding 与 joint space-time attention，而 ViViT 等还讨论了 factorized、divided 等注意力分解。理解这些变体的成本/精度权衡，有助于把 VideoMAE 放在更大的视频建模谱系中：它不试图改进注意力分解，而是用掩码策略解决“重建任务过于容易”的关键瓶颈。

### 7. 阅读路线与思考题

先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`；扩展论文、官方代码和更多资料见课程 README 的“扩展论文”和“官方资源”。阅读顺序建议：第 3.1 节说明帧下采样、cube embedding 和 token 数，第 3.2 节解释为什么随机掩码/帧掩码会泄漏、tube masking 如何阻断；第 3.3 节是 VideoMAE 的结构和损失；然后读第 4.2 节的消融（表 1、表 2）和第 4.3 节的数据效率（表 3），把“同数据集预训练”的数字与外部数据结果分开；最后读第 4.4 节表 6、表 7 的 SOTA 比较和 AVA 迁移。附录 6、7 可用于核对编码器-解码器细节和训练设置。可以继续对照 ImageMAE、TimeSformer/ViViT（注意力分解）、MaskFeat（特征重建）、MoCo v3（对比学习），以及课程 README 列出的官方实现与后续 VideoMAE V2 等资料。

思考题：请从 token 数公式出发，计算 16 帧、$224\times224$、tubelet 为 $2\times16\times16$ 时的 token 数，以及 90% 掩码后编码器看到的 token 数；为什么 tube masking 比随机 patch 掩码或帧掩码更难？为什么视频能承受比图像更高的掩码比例？非对称编码器-解码器在计算上省在哪里？解码器太浅或太深分别会怎样？为什么在 HMDB51 只有 3.5k 视频时 VideoMAE 仍能工作，而线性探针只有 38.9？K400 预训练的表示迁移到 SSv2 反而变差，这说明了什么？如果把 tube masking 换成“遮住整帧”，模型可能学到什么捷径？VideoMAE 的像素 MSE 目标有哪些潜在偏差，如何用特征或音频/文本辅助目标改进？课程 `impl/` 中的合成移动方块视频、四种时序聚合分类器和线性探针只是机制验证，不是 VideoMAE 在 Kinetics/SSv2 上的复现；课程讲义提到的 divided/factorized attention 是其它论文的设计，也不要与本文的 joint space-time attention 混淆。

## 扩展论文

- [Is Space-Time Attention All You Need for Video Understanding? (2102.05095)](https://arxiv.org/abs/2102.05095)
- [ViViT: A Video Vision Transformer (2103.15691)](https://arxiv.org/abs/2103.15691)
- [Video Swin Transformer (2106.13230)](https://arxiv.org/abs/2106.13230)
- [SlowFast Networks for Video Recognition (1812.03982)](https://arxiv.org/abs/1812.03982)
- [VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking (2303.16727)](https://arxiv.org/abs/2303.16727)

## 官方资源

- [VideoMAE 官方仓库](https://github.com/MCG-NJU/VideoMAE)
- [Hugging Face VideoMAE 文档](https://huggingface.co/docs/transformers/model_doc/videomae)

## 学习仓库与补充资料

- [TimeSformer 官方仓库](https://github.com/facebookresearch/TimeSformer)
- [PyTorchVideo](https://github.com/facebookresearch/pytorchvideo)
- [Hugging Face Video Classification 教程](https://huggingface.co/docs/transformers/tasks/video_classification)

## 读完要能回答

1. 3D patch/tubelet 相比逐帧 2D patch 多了什么时间信息？
2. joint space-time attention、divided space-time attention、factorized attention 的成本有什么不同？
3. 视频 MAE 为什么需要 tube masking？随机帧和时空块 mask 有什么区别？
4. 帧采样率/帧数和时间感受野如何权衡？
5. SlowFast 的双路径分别关注什么？
6. 视频分类/检测/时序定位的指标和误差分析有什么不同？

## 机制实验（本地可跑）

实现 tubelet embedding、帧/时间位置编码、时空 attention 和 mask reconstruction loss；用合成的“移动小方块/方向/速度”视频，对比帧平均、时间卷积、joint attention、divided attention 四种时序聚合对动作分类的影响，并做 mask ratio 消融。

## 真实任务（作品集）

用 VideoMAE-small 在 UCF101 的小子集或自己的短片段上线性 probe/微调，比较 4/8/16 帧采样和不同分辨率；报告 top-1、显存、每秒处理帧数，并分析慢动作/遮挡/镜头切换失败。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：36 · Qwen2.5-Omni](../../02-audio/36-qwen2.5-omni/README.md) · [下一站：38 · 视频生成与世界模型 →](../38-video-generation/README.md)
