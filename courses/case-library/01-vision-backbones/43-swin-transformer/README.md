# 43 · Swin Transformer

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Swin Transformer: Hierarchical Vision Transformer using Shifted Windows**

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

Swin 把 ViT 改造成层级式特征图，并用窗口注意力控制计算量。它是检测、分割、OCR 一类任务常用的视觉 backbone。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

Swin 的核心不是“把 ViT 的注意力改小”，而是同时改了三件事：把注意力限制在局部窗口、用移位窗口让相邻窗口交换信息、用 PatchMerging 构造多尺度层级。三者合起来，才得到既能控制计算量、又能服务检测和分割的视觉 backbone。

## 1. 这课解决什么问题

ViT 把图像切成固定大小的 patch，所有 token 做全局自注意力。设 token 数为 $N$，则注意力矩阵是 $N\times N$，计算量随 $N^2$ 增长；图像分辨率提高时，$N$ 增长很快，显存和延迟都难以承受。同时 ViT 通常只输出一个尺度的特征图，而目标检测、语义分割需要“高分辨率细节 + 低分辨率语义”的多尺度特征。

Swin 要解决的是：在不放弃 Transformer 表达力的前提下，把复杂度降到与图像大小近似线性，并产生类似 CNN 的层级特征。它用窗口注意力把每个 token 的比较范围限制在 $w\times w$ 的局部窗口；用移位窗口（shifted window）让信息跨过窗口边界；用 PatchMerging 让空间尺寸逐级减半、通道逐级加倍。读完后应能解释：窗口注意力如何降复杂度、移位为什么能扩大感受野、PatchMerging 如何产生多尺度、相对位置偏置与绝对位置编码的区别，以及 Swin 为什么更适合检测和分割。

## 2. 前置知识

需要先理解 ViT 的基本流程：图像切 patch、线性投影成 token、加位置信息、堆叠“多头自注意力 + MLP”的 Transformer block。自注意力公式为

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

其中 $Q$、$K$、$V$ 的形状都是 $(N,d)$，$d_k$ 是每个头的维度，除以 $\sqrt{d_k}$ 是为了稳定 softmax 的数值范围。还要知道 LayerNorm、残差连接、MLP、多头注意力的形状变换，以及张量在 $(B,H,W,C)$ 与 $(B,N,C)$ 两种布局之间的转换。复杂度分析只需数“有多少对 token 参与比较”，不必先学检测或分割。

## 3. 核心概念与公式

设特征图高 $H$、宽 $W$，token 数 $N=H\cdot W$，窗口边长 $w$（以 token 计），窗口数 $n_W=(H/w)(W/w)$。全图自注意力要比较 $N^2$ 对 token；窗口注意力只在每个窗口内比较，每个窗口有 $w^2$ 个 token，因此总比较次数为

$$
n_W\cdot(w^2)^2=\frac{HW}{w^2}\cdot w^4=HW\cdot w^2=N\cdot w^2
$$

当 $w$ 固定时，复杂度从 $\mathcal{O}(N^2)$ 降到 $\mathcal{O}(N\cdot w^2)$，对图像大小近似线性。以本课 $8\times8$ 特征图、$w=4$ 为例：$N=64$，$n_W=4$，每个窗口 16 个 token；全图比较 4096 对，窗口内共 $4\times256=1024$ 对。第二阶段 $4\times4$、$w=2$ 时，$N=16$，$n_W=4$，每个窗口 4 个 token，全图 256 对、窗口内 64 对。

窗口注意力还会加一个可学习的相对位置偏置：

$$
\mathrm{Attn}=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+B\right)V
$$

$B$ 的每个元素对应一对 token 的相对位移 $(\Delta h,\Delta w)$，取值范围是 $-(w-1)$ 到 $w-1$，因此需要 $(2w-1)^2$ 个偏置值，每个头一份。实现上先把二维位移压成一维索引，再用 `relative_bias` 查表。相对偏置让模型学习“相邻/对角/远处”的相对关系，而不是记住某个绝对坐标；它加在注意力 logits 上，不是加在输入 token 上。

移位窗口的做法是：对特征图做循环移位 `torch.roll(x, shifts=(-s,-s), dims=(1,2))`，再按 $w$ 切窗口。这样上一层的窗口边界被错开，新窗口会覆盖原来的相邻区域。循环移位会把图像边缘卷到另一侧，导致原本不相邻的区域进入同一窗口，所以必须加 mask：给每个位置一个区域编号，同一窗口内编号不同的位置在 softmax 前加上 $-100$，使其权重近似为 $0$。计算完后再反向 roll 回去，保持空间位置不变。

PatchMerging 把 $2\times2$ 相邻 token 拼成 $4C$ 维，再经 LayerNorm 和线性层降到 $2C$：

$(B,H,W,C)$ $\to$ 四个 $(B,H/2,W/2,C)$ 拼接 $\to$ $(B,H/2,W/2,4C)$ $\to$ $\mathrm{Linear}(4C\to2C)$ $\to$ $(B,H/2,W/2,2C)$。

这不是平均池化，而是可学习的下采样；空间减半、通道加倍，形成层级。

## 4. 模型结构 / 算法流程与数据流

本课 `impl/core.py` 的数据流是：

$(B,3,32,32)$ $\to$ `PatchEmbed`（$4\times4$ 卷积）$\to$ $(B,8,8,48)$

$\to$ stage1：`SwinBlock(48,3,w=4,shift=0)` $\to$ `SwinBlock(48,3,w=4,shift=2)` $\to$ $(B,8,8,48)$

$\to$ `PatchMerging` $\to$ $(B,4,4,96)$

$\to$ stage2：`SwinBlock(96,6,w=2,shift=0)` $\to$ `SwinBlock(96,6,w=2,shift=1)` $\to$ $(B,4,4,96)$

$\to$ 对 $H$、$W$ 求平均 $\to$ $(B,96)$ $\to$ LayerNorm $\to$ $\mathrm{Linear}(96,10)$。

每个 `SwinBlock` 的顺序是：LayerNorm $\to$ 可选循环移位 $\to$ `window_partition` 切窗口 $\to$ `WindowAttention`（带 mask）$\to$ `window_reverse` 还原 $\to$ 可选反向移位 $\to$ 加残差；然后 LayerNorm $\to$ MLP $\to$ 加残差。`window_partition` 把 $(B,H,W,C)$ 变成 $(B\cdot n_W,w^2,C)$，`window_reverse` 再还原。`compute_mask` 用行、列切片给不同区域编号，经 `window_partition` 后做差，得到 $(n_W,w^2,w^2)$ 的 mask，不同区域填 $-100$。

`WindowAttention` 内部一次线性投影生成 $QKV$，reshape 成多头，计算 $QK^\top$ 后加相对偏置，再乘 mask、softmax、乘 $V$、合并头并输出投影。`PatchMerging` 负责 $8\times8\to4\times4$、$48\to96$。`MiniSwin` 把上述模块串起来，最后全局平均池化并分类。

## 5. 训练目标与推理流程

本课用交叉熵训练 10 类分类，优化器为 AdamW、学习率 2e-3、weight_decay 1e-4、batch 64、15 epochs。`impl/run.py` 的 `main` 固定随机种子并调用 `evaluate` 统计测试 loss 和准确率。`impl/results.md` 报告 MiniSwin 有 210,220 个参数，最终 test_acc=0.3906；同一份结果还列出 MiniResNet 51.76%、MiniViT 39.84% 的对照。在只有 2048 张训练图、全部从零训练的条件下，ResNet 更强，这与“卷积先验在数据少时更省样本”一致；Swin 的优势通常依赖更大数据、更长训练和预训练。

推理时切换到 eval 模式，前向得到 logits 后取 argmax。真实 Swin 在分类任务上通常先在大规模数据上预训练，再微调；在检测/分割任务上则把不同 stage 的特征图送入 FPN、检测头或分割头，而不是只做全局池化。本课没有实现检测/分割头，也没有加载 timm 预训练权重，因此不能把 39.06% 当作 Swin 的通用性能结论。

## 6. 关键设计取舍与常见误区

**窗口大小是效率与上下文的权衡。** $w$ 越大，每个 token 能看到的局部范围越大，但窗口内注意力按 $w^2$ 增长；$w$ 越小越省，但需要更多层或移位来扩大感受野。Swin 通过“窗口内注意力 + 移位窗口”在局部性和全局性之间折中，而不是一味增大窗口。

**移位窗口必须配 mask。** 循环移位不是简单的“换一个网格切分”，它会把边缘区域卷到另一侧。没有 mask，原本不相邻的区域会互相注意，破坏空间局部性；mask 的作用是让同一窗口内来自不同区域的 token 不交换信息。实现时还要记得把结果 roll 回去，否则空间位置会错位。

**相对位置偏置不是绝对位置编码。** 绝对位置编码通常加在输入 token 上，告诉模型“你在第几行第几列”；相对偏置加在注意力分数上，告诉模型“你和我相差多少”。Swin 使用相对偏置，因此对平移更友好，也不需要为每个绝对坐标单独学习向量。两者不是互斥概念，但本课实现只用了相对偏置。

**PatchMerging 不是池化。** 它把 $2\times2$ 邻域拼接后做线性变换，保留并重组信息；平均池化只是取均值。PatchMerging 的可学习性让下采样过程能适应任务，但参数和计算也更多。

**层级结构为什么服务检测/分割。** 检测需要小目标的细节，分割需要逐像素的语义，二者都依赖多尺度特征。Swin 的 stage1 是 $8\times8$、stage2 是 $4\times4$，通道从 48 增到 96；这种“空间变小、语义变强”的层级与 CNN backbone 类似，方便接 FPN 等结构。ViT 的单一尺度特征需要额外设计才能获得同样的多尺度表示。

**常见误区。** “Swin 只是把 ViT 的注意力换成局部窗口”忽略了移位和 PatchMerging；“窗口注意力已经足够，不需要全局交互”错误，跨窗口信息要靠移位或全局层；“Swin 一定比 ResNet 强”也不成立，数据规模和预训练会改变结论；“相对位置偏置就是位置编码”混淆了加在输入和加在注意力上的区别。

## 7. 与本课机制实验的对应

`impl/core.py` 的函数与机制一一对应：`window_partition`/`window_reverse` 负责窗口切分与还原，`WindowAttention` 实现带相对偏置的窗口内多头注意力，`SwinBlock.compute_mask` 生成移位 mask，`PatchMerging` 实现层级下采样，`PatchEmbed` 把图像变成 token，`MiniSwin` 串起两阶段。`impl/run.py` 的 `evaluate` 和 `main` 负责训练与测试。

`impl/results.md` 验证了：PatchEmbed 输出 $(B,8,8,48)$；窗口切分后注意力在窗口内进行；$\mathrm{shift}=2$ 和 $\mathrm{shift}=1$ 的移位与 mask 路径能正常前向/反向；PatchMerging 产生 $(B,4,4,96)$；最终准确率 39.06%，高于随机 10%。这些是机制正确性的证据，不是论文复现。

课程 README 的机制实验还建议用 timm 加载 Swin-T 微调并打印各 stage 的 feature map 尺寸；当前 `impl` 没有使用 timm，也没有检测/分割头，因此这部分需要额外写脚本完成。可以在现有 MiniSwin 上做消融：去掉 shift、去掉 mask、去掉相对偏置、改变窗口大小、去掉 PatchMerging，观察准确率和训练稳定性；也可以把 stage 特征图尺寸打印出来，核对 $8\times8\to4\times4$ 的层级变化。

## 8. 自测与论文阅读提示

合上材料回答：1）窗口注意力如何把复杂度从 $\mathcal{O}(N^2)$ 降到 $\mathcal{O}(N\cdot w^2)$？2）shifted window 为什么能扩大感受野，mask 为什么不能省？3）PatchMerging 如何产生多尺度特征？4）相对位置偏置和绝对位置编码的区别是什么？5）为什么 Swin 比普通 ViT 更适合检测和分割？6）如果去掉移位窗口，模型会失去什么？

阅读 Swin 原文（arXiv:2103.14030）时，先看整体架构图和“窗口注意力 + 移位窗口”两节，再对照复杂度表理解 $\mathcal{O}(N\cdot w^2)$ 的来源；然后看相对位置偏置、PatchMerging 和消融实验，最后看检测/分割迁移结果。注意论文的 ImageNet/COCO/ADE20K 数字与本课 $32\times32$、2048 张图的 toy 结果不是同一规模。读完后用一段话说明：Swin 的层级结构如何同时服务分类、检测和分割，以及为什么“局部窗口 + 移位”比“全图注意力”更适合高分辨率视觉输入。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
- 作者：Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo
- 发表：ICCV 2021（2021）
- arXiv：<https://arxiv.org/abs/2103.14030>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

在 Swin 之前，把 Transformer 用于视觉的代表性工作是 ViT 和 DeiT。它们把图像切成固定大小的 patch，把所有 token 送入全局自注意力，并输出单一低分辨率特征图。这带来两个与视觉任务不匹配的问题。第一，视觉目标尺度变化很大：检测、分割既需要高分辨率的小目标细节，也需要低分辨率的语义表示，而 ViT 的单一尺度特征不方便接 FPN 或 U-Net 这类多尺度结构。第二，图像像素分辨率远高于文本中的词序列，全局自注意力的计算量随 token 数平方增长，在高分辨率分割或密集预测任务上代价难以承受。

论文的切入点是：视觉中的局部相关性很强，不必一开始就让每个 token 与全图所有 token 交互；如果只在局部窗口内计算注意力，再通过某种机制让窗口之间交换信息，就能把复杂度降到对图像大小近似线性，同时保留逐步下采样产生多尺度特征的层级结构。作者希望得到像 CNN 一样通用、能同时服务分类、检测和分割的 Transformer 骨干，而不是只适合低分辨率分类的模型。

### 2. 核心贡献

第一，提出层级式视觉 Transformer：从 $4\times4$ patch 开始，通过 PatchMerging 逐 stage 把相邻 patch 合并、空间尺寸减半、通道数加倍，形成类似 CNN 的多尺度特征图。第二，提出基于窗口的多头自注意力（W-MSA），把注意力限制在互不重叠的 $M\times M$ 窗口内，使复杂度随图像大小线性增长。第三，提出移位窗口（shifted window）机制：相邻 block 交替使用普通窗口划分和偏移后的窗口划分，让跨窗口信息通过新窗口流动；并用循环移位与注意力 mask 实现高效批量计算，避免引入不规则窗口带来的开销。第四，引入相对位置偏置代替绝对位置编码，并给出 Swin-T/S/B/L 四个模型规模，在 ImageNet 分类、COCO 检测、ADE20K 分割上证明该骨干的通用性；论文还指出层级设计对全 MLP 架构也有帮助。

### 3. 方法与结构

输入图像先经过 $4\times4$ 的 patch 划分并线性嵌入，得到 $H/4\times W/4$ 个 token、通道数 $C$。网络分为四个 stage，每个 stage 由若干 Swin Transformer block 组成，相邻 stage 之间用 PatchMerging 下采样。以 Swin-T 为例，嵌入通道数为 96，四个 stage 的 block 数为 2、2、6、2，注意力头数为 3、6、12、24，窗口大小为 7；Swin-S 使用 2、2、18、2 的深度，Swin-B 与 Swin-L 加深通道和头数，最小模型约 29M 参数、4.5 GFLOPs，最大模型在 $384\times384$ 输入下约 197M 参数。

窗口注意力的复杂度可用公式说明。设特征图有 $h\times w$ 个 token、通道数为 $C$，全局 MSA 的复杂度为

$$
\Omega_{\mathrm{MSA}}=4hwC^2+2(hw)^2C
$$

窗口边长为 $M$ 时，每个窗口有 $M^2$ 个 token，窗口数为 $(h/M)(w/M)$，窗口内注意力的复杂度为

$$
\Omega_{\mathrm{WMSA}}=4hwC^2+2M^2hwC
$$

当 $M$ 固定时，第二项从 token 数的平方降为线性，因而整体复杂度随图像大小线性增长。窗口内注意力还加入可学习的相对位置偏置：

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d}}+B\right)V
$$

$B$ 的元素由 token 之间的相对位移索引得到，参数矩阵大小为 $(2M-1)\times(2M-1)$ 每个头。它加在注意力 logits 上，而不是加在输入 token 上，因此表达的是“你和我相隔多远”的相对关系；论文也对比了 ViT 式绝对位置编码，发现相对偏置更有利于检测和分割。

移位窗口解决窗口之间不交流的问题。连续两个 block 中，第二个 block 使用偏移量为 $\lfloor M/2\rfloor$ 的窗口划分；实际实现先把特征图循环移位 $(-\lfloor M/2\rfloor,-\lfloor M/2\rfloor)$，再按普通窗口切分，这样窗口数量不增加. 循环移位会把边缘区域卷到另一侧，因此必须计算 mask：给每个位置记录它所属的区域编号，同一窗口内来自不同区域的位置在 softmax 前加上一个很大的负值（实现中常用 $-100$），使其注意力权重接近零；计算完成后再反向循环移位恢复空间位置。没有 mask 就会让原本不相邻的区域互相注意，只有移位加 mask 才既跨窗口交换信息又不破坏局部性。

PatchMerging 把 $2\times2$ 邻域 token 的通道拼接成 $4C$，经 LayerNorm 和线性层降到 $2C$，实现 $H/2\times W/2$、$2C$ 的下采样；它不是平均池化，而是可学习的通道重组。每个 block 采用 pre-norm 结构：LayerNorm、窗口注意力、残差相加，再 LayerNorm、MLP、残差相加。分类任务对最后 stage 做全局平均池化后接线性分类头；检测和分割任务则取各 stage 的多尺度特征图，分别送入 FPN、检测头或 UperNet 分割头，这正是层级结构相对 ViT 的主要优势。

### 4. 数据、训练与实验设置

ImageNet-1K 常规训练使用约 128 万张训练图像、5 万张验证图像和 1000 类，输入 $224\times224$；优化器为 AdamW，训练 300 个 epoch，余弦学习率衰减，20 个 epoch 的线性 warmup，批大小 1024，初始学习率 0.001，权重衰减 0.05，并采用 DeiT 中的大部分数据增强与正则化策略（RandAugment、Mixup、Cutmix、随机擦除、随机深度等，但不使用重复增强和 EMA）。更大的 Swin-B/Swin-L 还在 ImageNet-22K 上预训练，该数据集约 1420 万张图像、22K 类，训练 90 个 epoch，采用线性衰减学习率、5 个 epoch warmup、批大小 4096、初始学习率 0.001、权重衰减 0.01；随后在 ImageNet-1K 上微调 30 个 epoch，批大小 1024，学习率 $10^{-5}$，权重衰减 $10^{-8}$。

COCO 2017 检测实验使用 118K 张训练图、5K 张验证图和 20K 张测试开发图；消融在验证集上进行，系统级比较在 test-dev 上报告。消融比较 Cascade Mask R-CNN、ATSS、RepPoints v2、Sparse R-CNN 四种检测框架，统一使用多尺度训练（短边随机缩放到 480 至 800，长边不超过 1333）、AdamW、初始学习率 0.0001、权重衰减 0.05、批大小 16、3x schedule（36 个 epoch）。系统级结果使用改进版 HTC++，加入 instaboost、更强多尺度训练、6x schedule（72 个 epoch）、soft-NMS，并以 ImageNet-22K 预训练模型初始化。语义分割在 ADE20K 上评估，该数据集约 2 万张训练图、2 千张验证图、150 类；使用 UperNet 等分割头，比较不同规模 Swin 骨干，并取 ImageNet-22K 预训练的 Swin-L 报告最好结果。基线包括 ResNet、ResNeXt、ViT、DeiT、RegNet、EfficientNet 等。

### 5. 主要结果与证据

ImageNet-1K 常规训练下，Swin-T 达到 81.3% top-1，Swin-S 达到 83.0%，Swin-B 达到 83.5%；与复杂度相近的 DeiT-S（79.8%）相比，Swin-T 高 1.5 个百分点。Swin-B 在 $384\times384$ 输入下达到 84.5%，ImageNet-22K 预训练后 Swin-B 达到 86.4%、Swin-L 达到 87.3%，说明层级结构在更大数据和更大模型上继续扩展。检测上，HTC++ 与 Swin-L 在 COCO test-dev 上达到 58.7 box AP 和 51.1 mask AP，分别比此前最好结果高约 2.7 box AP 和 2.6 mask AP，且在与 ResNeXt101-64x4d 相近的模型大小、FLOPs 和延迟下高出约 3.6 box AP 与 3.3 mask AP。分割上，UperNet 与 Swin-L 在 ADE20K 验证集上达到 53.5 mIoU，比此前最好结果高约 3.2 mIoU；Swin-T/S/B 在同样设置下也均有竞争力。

消融实验（Table 4，以 Swin-T 为对象）清楚显示了各设计的贡献：去掉移位窗口后，ImageNet top-1 从 81.3% 降到 80.2%，COCO box/mask AP 从 50.5/43.7 降到 47.7/41.5，ADE20K mIoU 从 46.1 降到 43.3；这说明跨窗口信息对三个任务都重要，而且对密集预测更关键。位置编码方面，使用绝对位置编码时 top-1 为 80.5%、box AP 为 49.0、mask AP 为 42.4、mIoU 为 43.2；使用相对位置偏置时为 81.3/50.5/43.7/46.1，论文还指出绝对位置编码虽让分类略升 0.4%，却损害检测与分割。速度实验（Table 5）表明，循环移位的窗口注意力在保持精度的同时，Swin-T 的吞吐约为每秒 755 张图像，与不移位窗口的约 770 张图像接近，而朴素滑窗只有约 183 张图像；这说明“移位窗口 + 循环移位 mask”不是只停留在理论复杂度，而是实际可高效的实现。

### 6. 局限与影响

Swin 的局限在于：窗口注意力只让每个 token 直接看到局部窗口，跨窗口信息要靠移位和层数逐步累积，长距离依赖的路径比全局注意力更长；移位窗口的循环移位、mask 与反向还原增加了实现和调试成本；模型在 ImageNet-1K 上从头训练时对数据增强和正则化很敏感，较大模型需要 ImageNet-22K 预训练或强增强才能发挥优势。层级结构也限制了 stage 数量和分辨率，虽然检测和分割因此受益，但分类头通常只使用全局池化。论文的 COCO 最佳结果依赖 HTC++、instaboost、6x schedule 和 22K 预训练等系统级技巧，不能把“Swin 骨干”与“HTC++ 检测系统”的效果简单等同。最后，窗口注意力与相对位置偏置不是全局注意力的理论替代品；后续工作需要处理更高分辨率、训练稳定性和跨窗口建模等问题。

影响方面，Swin 把“窗口注意力 + 移位窗口 + 层级 patch 合并”确立为视觉 Transformer 的重要范式：Swin-V2 及大量检测、分割、视频骨干都沿用了层级窗口设计；它的相对位置偏置与窗口批量计算也影响了后续高效注意力实现；层级特征图使其天然适配 FPN/U-Net，这正是从“分类 Transformer”走向“通用视觉骨干”的关键一步。对视觉语言模型而言，Swin 说明了视觉编码器的归纳偏置、分辨率和特征层级会直接影响细粒度理解与多尺度能力，后续模型也会在视觉编码器中借鉴窗口注意力和多尺度特征；不过 Qwen2.5-VL 这类模型只是在视觉编码器中使用窗口注意力与少量全局层，并不等于复制 Swin 的移位窗口和 PatchMerging。课程的 $32\times32$、小规模 MiniSwin 实验只用于验证窗口切分、mask、PatchMerging 和数据流，其准确率不能当作 Swin 论文结果。

### 7. 阅读路线与思考题

阅读顺序建议：先看摘要、引言与图 1，明确 Swin 要同时解决“视觉实体尺度差异”和“高分辨率图像全局注意力代价”两个问题；再读整体结构图，理解 $4\times4$ patch、四 stage、PatchMerging 的层级下采样；接着读窗口注意力与复杂度公式，然后重点精读移位窗口、循环移位与 mask 的实现；之后看相对位置偏置、四个模型规模配置，以及 ImageNet、COCO、ADE20K 和消融表；最后看速度对比和检测/分割系统设置。阅读时把论文的 ImageNet 数字与课程 MiniSwin 的 toy 结果分开，不把后者当作论文精度。

思考题：1）为什么视觉 Transformer 需要层级特征图，单一低分辨率特征图在检测/分割上有什么问题？2）从 $\Omega_{\mathrm{MSA}}$ 到 $\Omega_{\mathrm{WMSA}}$，复杂度如何从平方级变成线性，窗口大小 $M$ 如何影响？3）移位窗口为什么能扩大感受野，mask 为什么不能省？4）循环移位后为什么还要还原，如何做到窗口数量不增加？5）相对位置偏置与绝对位置编码分别加在哪里、表达什么？6）PatchMerging 与平均池化有什么不同，为什么可学习的下采样可能更好？7）为什么移位窗口对检测/分割的提升比对分类更大？8）如果有更高分辨率输入，窗口大小、stage 数和全局注意力应如何权衡？9）Swin 的 COCO 结果依赖哪些检测框架和训练技巧，哪些增益应归因于骨干、哪些归因于系统？10）读后续 Qwen2.5-VL 时，如何区分“窗口注意力”和“Swin 式层级移位窗口”的异同？

## 官方资源

- [官方代码（microsoft/Swin-Transformer）](https://github.com/microsoft/Swin-Transformer)
- [技术文档（Hugging Face Swin）](https://huggingface.co/docs/transformers/model_doc/swin)

## 学习仓库与补充资料

- [timm 的 Swin 实现与预训练权重](https://github.com/huggingface/pytorch-image-models)
- [官方仓库中的检测/分割配置示例](https://github.com/microsoft/Swin-Transformer)

## 读完要能回答

1. 窗口注意力如何把复杂度从全图的平方级降下来？
2. shifted window 为什么能扩大感受野？
3. patch merging 如何产生多尺度特征？
4. 相对位置偏置和绝对位置编码的区别是什么？
5. 为什么 Swin 比普通 ViT 更适合检测和分割？

## 机制实验（本地可跑）

用 timm 加载 Swin-T，在一个小型分类数据集上微调；打印不同 stage 的 feature map 尺寸，解释层级结构如何为检测/分割服务。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：42 · ResNet](../42-resnet/README.md) · [下一站：44 · VLM 入门综述 →](../../02-vlm-families/44-vlm-survey/README.md)
