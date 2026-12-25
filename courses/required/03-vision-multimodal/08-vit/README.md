# 08 · ViT

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale**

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

ViT 把图像切成 patch 当作 token，是几乎所有 VLM 视觉编码器的共同起点。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

ViT 把图像切成 patch 当作 token，是几乎所有 VLM 视觉编码器的共同起点。本课要回答：一张图怎样变成 token 序列、patch size 如何影响显存和效果、class token 与全局池化有什么差别、ViT 为什么在大规模预训练后才超过 CNN、分辨率变化时位置编码怎么处理、self-attention 的复杂度是多少。`impl/core.py` 实现一个最小 ViT：patch 卷积嵌入、`[CLS]` token、可学习位置编码、Pre-LN Transformer encoder 和分类头，并在 CIFAR-10 子集上从头训练，与同数据的小 ResNet 对照。

## 2. 前置知识

需要 Transformer encoder 的结构：多头自注意力、LayerNorm、残差、FFN；需要 CNN 的基本概念，尤其是卷积核、步幅和感受野；还要会处理图像张量 $(B,C,H,W)$、`flatten`、`transpose` 以及分类交叉熵。01/02 课的基础可以直接复用。

## 3. 核心概念与公式

设输入图像 $X\in\mathbb{R}^{B\times3\times H\times W}$，patch 边长为 $P$，则每个方向的 patch 数为 $H/P$ 和 $W/P$，序列长度 $N=(H/P)(W/P)$。每个 patch 展平后是 $3P^2$ 维向量，经过一个线性层 $E\in\mathbb{R}^{C\times3P^2}$ 映射到 $C=d_{\text{model}}$ 维。数学上这就是

$$
z_p = E x_p + b
$$

其中 $x_p$ 是该 patch 展平后的像素。工程上用 `nn.Conv2d(in_channels, C, kernel_size=P, stride=P)` 一次完成：它的每个卷积核恰好覆盖一个不重叠 patch，权重形状是 $(C,3,P,P)$，等价于把每个 patch 的 $3P^2$ 个像素乘以一个 $C\times3P^2$ 的矩阵（加上偏置）。因此“patch 卷积”不是额外的 CNN 特征提取，而是把 patch 投影成 token 的一种高效写法。

得到 $N$ 个 patch token 后，在前面拼一个可学习的 `[CLS]` token，序列长度变为 $N+1$。再加上可学习位置编码 $E_{\text{pos}}\in\mathbb{R}^{(N+1)\times C}$，每个 token 位置一个向量。随后经过若干 Transformer block：每个 block 是 pre-LN 的自注意力与 FFN 两个残差子层，

$$
x \leftarrow x + \mathrm{MSA}(\mathrm{LN}(x))
$$

$$
x \leftarrow x + \mathrm{MLP}(\mathrm{LN}(x))
$$

最后取 `[CLS]` 位置的输出 $h_{\text{cls}}\in\mathbb{R}^{C}$，经过 LayerNorm 和线性分类头得到类别 logits。也可以对所有 patch token 做全局平均池化再分类；`[CLS]` 的好处是它一开始就在序列里，可以参与注意力并学习汇总，池化则对分辨率变化更直接，但两者都能工作，不能简单说哪个必然更好。

注意力矩阵是 $(N+1)\times(N+1)$。单头 attention 的分数计算需要 $QK^\top$，复杂度约 $\mathcal{O}(N^2C)$，计算量随 token 数平方增长。$P$ 越小，$N$ 越大：图像细节保留得更多，但序列变长，显存和计算按平方增长；$P$ 越大，序列短、成本低，但每个 token 混合的信息更粗。这是 ViT 的核心取舍。

ViT 缺少卷积的局部性、平移等变性等强先验，因此在小数据上通常需要更强正则或更多数据；原论文的结论也建立在大规模预训练与迁移之上。这里不声称任何具体论文数值，只用“数据规模影响架构优劣”的定性事实。改变输入分辨率时，patch 数会变，位置编码长度也随之不匹配；常见做法是对位置编码做一维/二维插值或重新训练，而不是直接截断或用零填充。本实现的位置编码只覆盖训练时的 $(N+1)$ 个位置，超出不会自动处理。

## 4. 模型结构 / 算法流程与数据流

`PatchEmbedding` 断言 `image_size % patch_size == 0`，计算 `grid=image_size//patch_size`、`num_patches=grid*grid`；前向中 `proj` 输出 $(B,C,\text{grid},\text{grid})$，`flatten(2)` 变成 $(B,C,N)$，`transpose(1,2)` 变成 $(B,N,C)$。`ViTBlock` 复用 `nn.MultiheadAttention`，设置 `batch_first=True`、`need_weights=False`；先 `norm1`，做 $Q/K/V$ 都为 $h$ 的自注意力，残差相加；再 `norm2`，过 `Linear(C,mlp_hidden)→GELU→Linear(mlp_hidden,C)` 的 MLP，再残差。`MiniViT` 的 `cls_token` 形状 $(1,1,C)$，`expand` 到 $(B,1,C)$；`pos_embed` 形状 $(1,N+1,C)$；`blocks` 用 `ModuleList` 堆叠；最终 `norm` 后取 `x[:,0]` 经 `head` 输出。以 CIFAR 配置为例，image 32×32、patch 4、$d_{\text{model}}$ 64，patch 卷积输出 $(B,64,8,8)$，展平后 $N=64$，拼上 cls 得 $(B,65,64)$，这个序列过 block 后仍为 $(B,65,64)$，分类头输出 $(B,10)$。模型参数量为 75,082。

## 5. 训练目标与推理流程

训练目标是 10 类分类交叉熵。数据为 `data/cifar10_tiny.pt`，2048 train / 512 test，AdamW、学习率 2e-3、weight decay 1e-4、batch 64、15 epochs。实际输出中训练损失从 2.1060 降到 1.3780，测试损失 1.6637、测试精度 0.3984；同数据上的 MiniResNet 测试精度 0.5176。这个对照说明：在只有 2048 张图、没有大规模预训练的条件下，ViT 的测试精度低于卷积网络，符合“ViT 数据饥渴”的预期；不是代码写错，也不能据此断言 ViT 架构更差。推理流程与训练前向相同：输入图像 → patch 投影 → 拼 cls → 加位置编码 → 堆叠 block → 取 cls → 分类；评估时切换到 eval 模式，用 argmax 得到类别。`impl/README.md` 还给出了与论文的差异：原论文用 16×16 patch、更大的模型和 ImageNet-21k/JFT 预训练，本实现用 4×4 patch 是为了在 32×32 的 CIFAR 图上有足够 patch 数，没有预训练和复杂增强。

## 6. 关键设计取舍与常见误区

第一，patch 大小不是越小越好：小 patch 提供更细的 token，但 $N$ 变大约平方推高 attention 成本和显存；大 patch 便宜但信息更粗。第二，`[CLS]` 与全局池化都是聚合方式，前者可学习、能参与注意力，后者简单且对输入尺寸变化更友好；本实验用 cls，不应把 cls 说成唯一正确做法。第三，位置编码的形状必须是 $(1,N+1,C)$，且与输入分辨率强绑定；改变分辨率要做插值或重训，不能只加长度。第四，patch 卷积必须 `kernel_size=stride=P` 才是不重叠 patch；如果 stride 不同，就变成重叠 patch，token 数量也变了。第五，ViT 的“全局感受野”是它的优势，但全局注意力也带来 $\mathcal{O}(N^2)$ 的代价；小图用 4×4 patch 后仍有 $64+1$ 个 token，比 16×16 设置便宜。第六，在小数据上，ViT 往往需要强增强、正则或预训练；本实验的低精度是数据规模问题，不是实现 bug。第七，不要只看 accuracy：测试集只有 512 张，单个 checkpoint 的一次结果有波动；应报告多次实验或置信区间。第八，本实现复用了 PyTorch 的 `nn.MultiheadAttention`，因为注意力细节已在 02 课手写过；它的 $Q/K/V$ 投影在模块内部，`need_weights=False` 只是不返回权重，不是不计算注意力。

## 7. 与本课机制实验的对应

`PatchEmbedding` 负责“图像变 token”、`ViTBlock` 负责“token 之间全局交互”、`MiniViT` 负责拼 cls、加位置编码、分类，三者正好对应本课的数据流。`run.py` 打印 train/test 形状、参数量 75,082、patch 数 64、每轮 loss 和精度，并与 MiniResNet 对照。结果中的测试精度 0.3984 与 ResNet 的 0.5176 是理解“归纳偏置与数据规模”的直接证据；README 的机制实验允许加载 timm/官方权重做微调，或对比不同 patch size、$d_{\text{model}}$、层数、数据增强（Mixup/CutMix）的影响。做这些消融时，应固定数据预算和训练轮数，记录数据量、训练轮数和最终精度，而不是只跑一次就下结论。若把实验迁移到真实模型，首先要解决的是预训练权重、输入归一化和位置编码分辨率适配，而不是把 CIFAR 配置直接放大。

## 8. 自测与论文阅读提示

先回答 README 的五个问题，并能对任意 $H$、$W$、$P$ 算出 token 数、位置编码形状和 attention 复杂度。读主论文《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》（arXiv:2010.11929）时重点看 patch embedding 的数学定义、`[CLS]` token、位置编码、归纳偏置/数据规模的讨论和不同预训练数据量下的对比；再读官方代码（google-research/vision_transformer）或 timm 实现，对照 `PatchEmbedding`。建议做一个消融：把 patch_size 从 4 改成 8，观察 token 数、参数量、训练时间和精度如何变化；再实现全局平均池化版本，比较 cls 与池化的差别。注意区分“在某个数据规模下的实验现象”和“架构的普遍结论”，不要复述未经核实的论文数值。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
- 作者：Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby
- 发表：ICLR 2021（2021）
- arXiv：<https://arxiv.org/abs/2010.11929>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

在 ViT 出现之前，图像识别的主流架构是卷积神经网络。卷积把局部感受野、权重共享和平移等变性作为先验写进结构，使模型在中小规模数据上就能学到可迁移的视觉特征；ResNet、EfficientNet 等模型在 ImageNet 等基准上长期占据主导。Transformer 在自然语言处理中已经证明，纯注意力架构可以从大规模数据中学习长距离依赖，但把整张图像按像素输入 Transformer 的计算量不可接受：若每个像素都当成一个 token，序列长度随图像宽高之积增长，而注意力对序列长度是平方复杂度。

一个自然的办法是把图像切成小块，把每个 patch 当成一个“视觉单词”。这样序列长度从像素级降到 patch 级，Transformer 的矩阵计算就可以直接应用于图像。问题在于：这种看起来简单直接的迁移是否真的有效？卷积的局部性先验被去掉后，ViT 在什么数据规模下才能与卷积网络相比？如果把图像切成固定大小的 patch，位置编码和输入分辨率变化时如何处理？与当时最强的卷积模型相比，ViT 需要多少预训练数据、多少计算才能在 ImageNet 等任务上追上甚至超过它们？论文要回答的并不只是“能不能用 Transformer 做图像分类”，而是归纳偏置、数据规模与架构选择之间的关系。

标题“An Image is Worth 16x16 Words”点出了基本操作：把图像划分为 $16\times16$ 的 patch，把每个 patch 当成一个词。论文的核心主张是，当预训练数据达到数亿张图像时，ViT 可以接近或超过优秀的卷积网络，同时训练所需的计算资源更省；但在数据不足时，缺少卷积先验会使 ViT 明显弱于同规模 CNN。这个结论具有方法论意义：要评估一个架构，不能只看它在小数据上的表现，还要看数据规模、预训练方式和迁移设置。

### 2. 核心贡献

第一，论文提出 Vision Transformer（ViT）。它把图像切成不重叠的 patch，将每个 patch 展平后线性投影成 token，在前面加一个可学习的分类 token，再加位置编码，然后直接送入标准的 Transformer encoder，最后用分类 token 的输出做类别预测。整个模型几乎不依赖视觉专用模块，卷积只以“patch 线性投影”这个等价形式出现。

第二，论文给出了清晰的数学等价关系。把 patch 投影写成矩阵乘法，等价于用一个卷积核大小和步长都等于 patch 大小的二维卷积；这说明 token 化不是额外的特征提取器，而是把图像转换为序列的线性映射。ViT 的主体是原版 Transformer encoder 的堆叠，这使它的结构与 NLP 模型可以直接共享实现和分析。

第三，论文系统研究了数据规模的影响。它在 ImageNet、ImageNet-21k 和 JFT-300M 等不同规模的预训练数据上训练 ViT，再迁移到 ImageNet、CIFAR、VTAB 等下游任务。结果显示，数据规模较小时卷积网络仍然更强；随着预训练图像增加到数亿张，ViT 的表现迅速提升并达到当时的最好水平，说明大规模预训练可以在相当程度上弥补卷积归纳偏置的缺失。

第四，论文给出了与 Big Transfer、Noisy Student 等强卷积模型的比较，并在 VTAB 的多个任务上检验迁移能力。ViT 在数据充足时不仅 ImageNet 上有竞争力，在跨任务迁移和少样本设置下也表现出良好的扩展性；论文还展示了混合模型——用 ResNet 特征图代替 patch 输入——的对照。

第五，论文进行了大量结构与训练消融：patch 大小、模型规模、预训练数据规模、位置编码类型、分类 token 与全局池化、微调分辨率、混合卷积前端等。它为后续视觉 Transformer 的设计提供了实验依据，也明确了“更大数据加更大模型”这一视觉基础模型路线的可行性。

### 3. 方法与结构

设输入图像为 $X\in\mathbb{R}^{H\times W\times C}$，patch 边长为 $P$，则每个方向上的 patch 数为 $H/P$ 和 $W/P$，序列长度为

$$
N=\frac{HW}{P^{2}}.
$$

每个 patch 展平为 $P^{2}C$ 维向量，经过一个可学习的线性映射 $E\in\mathbb{R}^{P^{2}C\times D}$ 得到 $D$ 维 token。若把图像按 patch 展开成矩阵 $X_p\in\mathbb{R}^{N\times P^{2}C}$，则 patch 表示是

$$
Z_0=X_pE\in\mathbb{R}^{N\times D}.
$$

工程上用一个 `Conv2d(C, D, kernel_size=P, stride=P)` 实现，它恰好把每个不重叠 patch 映射成一个 token。这个卷积不是卷积神经网络的局部特征提取层，而是 patch 嵌入的等价实现，不能据此说 ViT 使用了 CNN 先验。

得到 $N$ 个 patch token 后，论文在前面拼接一个可学习的分类 token $z_{\mathrm{cls}}\in\mathbb{R}^{D}$，再对所有 token 加可学习的位置嵌入 $E_{\mathrm{pos}}\in\mathbb{R}^{(N+1)\times D}$。设拼接后的 token 为 $Z\in\mathbb{R}^{(N+1)\times D}$，则

$$
Z_0=[z_{\mathrm{cls}};\,Z_p]+E_{\mathrm{pos}}.
$$

分类 token 会像普通 token 一样参与每一层自注意力和前馈网络，最终从它的输出表示经过 LayerNorm，再接分类头（预训练时是带一个隐藏层的 MLP，微调时是单个线性层）得到类别 logits；也可以对 patch token 的输出做全局平均池化再分类。分类 token 的角色是让模型在一个固定位置聚合全局信息，但它并非唯一可行方案。

主干是 $L$ 层 Transformer encoder。每层由多头自注意力和多层感知机两个子层组成，原始 ViT 采用 pre-LN，即先归一化再进入子层，并加残差：

$$
Z\leftarrow Z+\mathrm{MSA}(\mathrm{LN}(Z)),
$$

$$
Z\leftarrow Z+\mathrm{MLP}(\mathrm{LN}(Z)).
$$

其中 $\mathrm{MSA}$ 是多头自注意力，$\mathrm{MLP}$ 通常是线性层、GELU 激活、线性层。与原始 Transformer 的编码器相比，ViT 去掉了 decoder，也不使用交叉注意力；它只需把整张图的所有 patch 作为序列一起处理。注意力本身对位置没有内在概念，因此位置编码必不可少，否则打乱 patch 顺序仍会得到相同的集合表示。

以 ViT-B/16 为例，patch 边长 $P=16$，输入分辨率 $224\times224$ 时 $N=196$，加上分类 token 得到序列长度 197；模型有 12 层、隐藏维度 768、12 个注意力头、MLP 中间维度 3072，参数量约 8600 万。ViT-L/16 用 24 层、隐藏维度 1024、16 个头、MLP 中间维度 4096，约 3.07 亿参数；ViT-H/14 用 32 层、隐藏维度 1280、16 个头、MLP 中间维度 5120，约 6.32 亿参数。较大的 patch（如 32）会减少序列长度、降低计算量，但每个 token 覆盖的图像区域更粗；较小的 patch（如 14 或 16）保留更多细节，却增加 token 数和二次注意力成本。

数据流可以概括为：图像按 patch 切分并线性投影成 $N$ 个 token；拼接可学习分类 token；加位置嵌入；经过 $L$ 层 pre-LN Transformer；取分类 token 的输出；接线性头得到类别。训练时，模型使用图像标签做分类交叉熵；做迁移时，可以冻结或微调编码器，再接一个新的线性头。改变输入分辨率时，patch 数 $N$ 改变，位置嵌入的长度也随之改变；若继续使用原分辨率的位置表，就需要插值或重新适配。原论文在更高分辨率微调时对位置编码做了插值，这一细节在复现时需要明确，不能直接把旧表按新长度截断或补零。

复杂度方面，自注意力的关键矩阵形状为 $(T\times T)$，这里 $T=N+1$。其计算量与 $T^{2}D$ 大致成正比，显存也与 $T^{2}$ 相关；因此 patch 越小、分辨率越高，成本增长越快。这与卷积网络随空间分辨率近似线性增长的模式不同，是 ViT 在检测、分割、高分辨率推理中需要专门优化的原因。位置嵌入是逐位置的向量，它提供绝对位置信息，但没有显式的二维几何先验；论文发现默认的可学习一维位置嵌入足够有效，附录中尝试的二维和相对位置方案差别很小，后续工作又发展出旋转位置等变体。

### 4. 数据、训练与实验设置

ViT 的预训练数据主要有三类。ImageNet-21k 包含约 1400 万张图像、约 2.1 万个类别；JFT-300M 是 Google 内部的私有图像数据集，约 3.03 亿张图像、约 1.8 万个类别；此外还在 ImageNet（约 130 万张、1000 类）上做预训练对照。论文用“预训练数据规模”为核心变量，比较在 ImageNet、ImageNet-21k 和 JFT-300M 上训练后迁移到下游的结果。由于 JFT-300M 不公开，论文也说明其结论依赖于能否获得类似规模的预训练数据；这是理解“ViT 为什么需要大数据”的重要背景，不是所有 ViT 复现都能重新生成同样的结果。

主结果的预训练采用监督分类目标（使用 ImageNet、ImageNet-21k 或 JFT 的标签），不是对比学习；附录还报告了一个初步的掩码 patch 预测自监督实验：遮住 50% 的 patch，预测被遮 patch 的 3-bit 平均颜色（512 种颜色），在 JFT 上训练约 1M 步后做少样本评估，作者认为自监督 ViT 有前景。优化器为 Adam，动量参数为 $\beta_1=0.9$、$\beta_2=0.999$，权重衰减设为 0.1，batch 大小为 4096；使用线性学习率 warmup 和线性学习率衰减，具体学习率随模型规模和预训练数据变化，例如 ViT-H/14 在 JFT-300M 上为 $3\times10^{-4}$，ViT-B/16 为 $8\times10^{-4}$。具体训练细节写在论文附录，阅读时要区分预训练分类头与微调任务头。预训练使用 $224\times224$ 分辨率；迁移到 ImageNet 时，ViT-L/16 在 $512\times512$ 下微调，ViT-H/14 在 $518\times518$ 下微调，以利用更高分辨率。微调阶段使用 SGD with momentum，batch 大小为 512，并在部分设置下使用 Polyak 平均；这些是论文迁移实验的具体配方，不宜与后面的通用微调实践混同。

评测任务分三类。第一是 ImageNet 分类，用 top-1 准确率比较，既有从头训练的配置，也有预训练加微调；第二是 ImageNet ReaL 等分布偏移下的分类，以及 CIFAR-10、CIFAR-100、Oxford-IIIT Pets、Oxford Flowers 等小规模数据集；第三是 VTAB（Visual Task Adaptation Benchmark），包含 19 个不同视觉任务，用来衡量跨类别、跨领域的迁移表现。论文还在少样本设定下训练线性分类器，以检查 ViT 在标签预算较低时的表现。对照模型包括 Big Transfer（BiT）、Noisy Student 等基于卷积网络的大规模模型，它们分别代表大规模有监督预训练和自训练/伪标签路线；论文在相同的类别分类指标下比较，比较的是预训练方法、模型规模和迁移设置的组合，而不是仅比较单一架构。

ViT 的训练与微调有两个关键区别。预训练时，大规模数据提供足够的监督信号，模型从头学习 patch 组合和类别判别；微调时，可以使用较小分辨率或更高分辨率，调整学习率和训练轮数，并把预训练权重迁移到新任务。少样本线性分类和全量微调也不是同一回事：前者冻结 ViT 表示，只训练线性分类器，考察特征本身的可分性；后者更新整个模型，考察任务适配能力。论文在 ImageNet 上报告了全量微调、从头训练和若干少样本设置的结果：全量微调通常最好，而少样本线性分类也显示预训练表示本身具有较好的可分性，这对判断“预训练学到了什么”很重要。

消融方面，论文考察 patch 大小（例如 $32\times32$、$16\times16$、$14\times14$）、模型规模（B、L、H）、预训练数据规模、位置编码方案（无位置编码、一维/二维位置嵌入与相对位置）、分类 token 与全局平均池化、混合模型的 ResNet 前端，以及微调分辨率等。需要特别指出，这些消融在不同模型规模和数据集上并不总能得到相同的绝对数值；论文的主要结论是：在足够大的预训练数据下，ViT 与当时最优卷积模型具有竞争力；在较小数据下，卷积网络仍然更强；patch 大小需要在细节表达、序列长度和计算量之间折中。

### 5. 主要结果与证据

在 ImageNet 上，论文报告经过大规模预训练后，ViT 可以达到或超过当时最强的卷积模型。最具代表性的结果是 ViT-H/14：在 JFT-300M 上预训练后，ImageNet top-1 准确率约为 88.6%，与 BiT、Noisy Student 等强模型处于同一水平，且在更高分辨率微调后进一步提升；ViT-L/16 在 ImageNet-21k 或 JFT-300M 上预训练后也在 ImageNet 上表现很强。论文同时给出了 ImageNet 上的训练计算成本对比，说明 ViT 在达到同等或更好结果时，并不需要更多的训练计算；这与“Transformer 只适合语言模型”的直觉不同，其关键前提是大规模预训练。

论文的第二个核心证据是数据规模的交叉点。当预训练只使用 ImageNet 时，ViT 在 ImageNet 和其他小数据集上通常不如同规模的卷积网络，尤其是 ResNet/BiT；随着预训练数据从 ImageNet 增加到 ImageNet-21k、再到 JFT-300M，ViT 的优势逐渐显现，并在 ImageNet、ImageNet ReaL、CIFAR、Pets、Flowers 等任务上达到甚至超过 BiT 的结果。这个趋势比某一个单点准确率更有说服力：它表明 ViT 并非本质上弱于卷积，而是缺少一个能替代卷积局部性先验的大数据环境。论文据此讨论了“归纳偏置与数据规模”的权衡：卷积强在数据效率，ViT 强在从大规模数据中学习全局关系。

在 VTAB 的 19 个任务上，ViT-H/14 与 ViT-L/16 相比强卷积基线取得了有竞争力的平均成绩，并在部分任务上更好；不同任务的结果差异较大，有几何定位、目标计数、细粒度分类等不同难度。VTAB 的结果支持“ViT 学到了可迁移的视觉表示”，但也说明其优势并非在每个任务上都会出现，不能把 ImageNet 的单一结论外推到所有视觉任务。

在少样本和线性分类评估方面，论文观察到预训练数据越多，ViT 在 Few-shot 线性分类上的表现越好；在 JFT-300M 上预训练的 ViT 可以超过 BiT 等强模型。少样本线性分类的结果再次表明显著的数据规模对 ViT 至关重要。混合模型的结果则更有趣：把 patch 嵌入替换为 ResNet 特征图，在较小模型规模上能优于纯 ViT，但随着模型增大，差距逐渐消失；这说明卷积先验对容量较小的模型更有价值，而大模型在大规模预训练下可以从数据中学到足够的空间结构。

消融实验的结论可以概括为：模型规模增大、预训练数据增多都能显著改善结果；patch 越小越有利于细粒度任务，但 $N$ 增大使计算更贵；位置编码采用可学习向量即可取得好效果，正弦编码与学习编码的差别没有决定性意义；分类 token 和全局平均池化都能工作，后者改动简单。论文还比较了不同微调分辨率，说明高分辨率能提升部分任务表现，但需要适配位置编码并增加计算。由于论文中不同表格使用了不同预训练数据和微调设置，阅读具体数字时不能只看模型名而忽略数据、分辨率和训练预算。

在理论解释上，论文没有声称 ViT 具有比 CNN 更强的表达能力，也没有证明它一定更优。它提供的是一种现象学解释：卷积的局部和平移等变先验对中小数据有利；当数据规模足够大时，Transformer 可以从数据中学习到类似的局部性和组合性，而全局自注意力带来的灵活关系建模可以带来收益。这个解释与结果一致，但也留下了问题：需要多少数据才能跨过转折点，以及计算和数据成本的平衡如何随任务变化，论文没有给出普适定律。

### 6. 局限与影响

第一，ViT 对数据的需求很高。没有大规模预训练时，它在 ImageNet 等中小数据集上通常明显弱于同规模 CNN；论文中最强的结果依赖 JFT-300M 或 ImageNet-21k，而 JFT-300M 是私有数据，这限制了结果的可复现性。对许多实际团队来说，预训练数据规模、采集成本、标注策略和计算资源才是能否使用 ViT 的前提，不能把论文结论简化为“Transformer 比 CNN 好”。

第二，ViT 的注意力在序列长度上呈二次方增长。图像分辨率提高或 patch 变小时，token 数增加，计算与显存迅速上升。原论文主要做 ImageNet 分辨率下的分类，尚未系统解决高分辨率检测、分割和长视频中的效率问题；后续才出现 Swin、层次化 ViT、线性注意力、FlashAttention 和稀疏注意力等方向。位置编码也需要随分辨率适配，直接迁移到不同尺寸时，需要插值或重新设计。

第三，ViT 缺少卷积的局部性和平移等变性先验，这在小数据、低分辨率、需要精确局部结构（如目标检测中的边框、关键点）的任务上可能不是优势。论文表明数据足够多时这不是问题，但实践中往往需要在模型规模、预训练数据、推理成本和任务适配之间做选择。分类 token 便于聚合，但不是唯一方法；全局池化、层次化特征和卷积前端在后续工作中都可能更适合某些任务。

第四，论文的训练与评测集中在图像分类和 VTAB 迁移，安全性、鲁棒性、分布偏移、对抗攻击、公平性和可解释性没有系统展开。ViT 的全局注意力还可能对图像中的某些 patch 过度依赖，对抗扰动和遮挡的鲁棒性与卷积模型的差别需要具体任务验证。论文报告的少样本与迁移结果也受预训练类别、数据清洗和微调策略影响，不能脱离这些条件孤立解读。

尽管有这些局限，ViT 的影响是架构级别的。它使视觉编码器第一次可以像语言模型一样使用标准 Transformer 和可扩展的训练配方，直接催生了 CLIP、ALIGN 等多模态图文对齐模型：这些模型用 ViT 作为图像塔，把图像 patch token 与文本 token 放进统一的对比学习目标。后续的 DINO、MAE、BEiT 等工作也大量沿用 ViT 骨架，只是把预训练目标从监督分类换成自蒸馏、掩码重建或对比学习。现代多模态大模型中的大多数视觉编码器都可以追溯到 ViT 的基本思想：把图像 token 化，让注意力在图像内部以及图像与文本之间交换信息。ViT 也提示了一种更一般的观点：只要把非序列数据切分成离散单元并给出位置编码，Transformer 就可以作为通用架构；数据规模和训练目标往往比手工设计的领域先验更决定最终效果。

### 7. 阅读路线与思考题

阅读时先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`，扩展论文与官方资源见课程 README。建议先读论文的引言和结构图，明确 patch 嵌入、分类 token、位置编码和 Transformer encoder 的顺序；再读第 3 节的复杂度讨论与第 4 节的预训练/迁移设置；最后看第 5 节的 ImageNet、VTAB 和消融表。读图时自己写出 $(B,H,W,C)$ 到 $(B,N,D)$ 的变化，以及注意力矩阵的形状，不要把 patch 卷积误认为额外的 ResNet 特征提取器。

可以带着以下问题读。第一，为什么把图像切成 patch 后可以直接用 Transformer，patch 大小 $P$ 如何影响 token 数、位置编码长度和计算量？第二，patch 线性投影为什么等价于 `Conv2d`，这能否说明 ViT 使用了卷积先验？第三，分类 token 和全局平均池化在聚合信息上有什么差别，为什么二者都能工作？第四，ViT 在什么数据规模下超过卷积网络，为什么 ImageNet、ImageNet-21k 和 JFT-300M 的结果趋势不同？第五，位置编码是绝对还是相对，输入分辨率变化时为什么需要插值或重新适配，而不能直接使用原位置表？第六，论文的消融中哪些结论来自相同预训练预算，哪些数字不能跨表格比较？第七，BiT 和 Noisy Student 分别代表什么训练范式，ViT 与它们的比较公平性在哪里？第八，ViT 的二次复杂度和 patch 大小的取舍如何影响检测、分割和高分辨率推理？第九，CLIP、MAE、DINO 等工作分别继承或改变了 ViT 的哪些部分？第十，如果只能在一个小规模、无大规模预训练的数据集上训练视觉模型，你会选择 CNN 还是 ViT，为什么？如果能从图像张量一路写出 ViT 的前向、损失和迁移评估流程，并解释“数据规模胜过归纳偏置”的边界，就把握了这篇论文的核心。

## 官方资源

- [官方代码（google-research/vision_transformer）](https://github.com/google-research/vision_transformer)
- [技术文档（Hugging Face ViT）](https://huggingface.co/docs/transformers/model_doc/vit)

## 学习仓库与补充资料

- [lucidrains/vit-pytorch（从零实现）](https://github.com/lucidrains/vit-pytorch)
- [timm 的 ViT 实现与预训练权重](https://github.com/huggingface/pytorch-image-models)

## 读完要能回答

1. 一张图是怎样变成一串 token 的？patch size 如何影响显存和效果？
2. class token 和全局池化有什么差别？
3. ViT 为什么在大规模预训练后才会超过 CNN？
4. 分辨率变化时位置编码如何处理？
5. ViT 的 self-attention 计算复杂度是什么？

## 机制实验（本地可跑）

实现一个 ViT-Tiny，在 CIFAR-10 上从头训练；或加载 timm/官方权重做微调。与相近参数量的 ResNet 对比，记录数据量、训练轮数和最终精度。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：07 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE](../../02-llm-basics/07-llm-inference-efficiency/README.md) · [下一站：09 · 视觉自监督：对比学习与掩码建模 →](../09-self-supervised-vision/README.md)
