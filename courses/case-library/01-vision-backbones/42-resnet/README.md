# 42 · ResNet

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Deep Residual Learning for Image Recognition**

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

ResNet 解决了深层网络的退化问题，是 CNN 视觉编码器的基准。理解 residual connection，是后面读 ViT、Swin 和混合视觉编码器的前提。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

ResNet 的直觉可以用一句话概括：让网络学习“在输入上还差多少”，而不是从头学习“输出是什么”。这个看似简单的加法，改变了极深网络的优化行为，也让“层级视觉 backbone”成为可能。本课从退化问题讲起，落到残差块、shortcut、BatchNorm 和本课的 MiniResNet 数据流。

## 1. 这课解决什么问题

卷积网络加深后，理论上容量更大，效果应该更好；但 ResNet 论文中的 plain 网络出现了“层数越深，训练误差反而越高”的现象。这不是过拟合：过拟合是训练集误差低、测试集误差高；退化（degradation）是训练集误差本身就变差，说明优化器没能把更深的网络训练好。

更深网络至少可以复制浅层网络：把新增层做成恒等映射即可。问题在于，让若干非线性层从零学出精确恒等映射并不容易。ResNet 把目标映射写成 $H(x)=F(x)+x$，网络只需学习残差 $F(x)$。如果额外层没有用，把 $F(x)$ 推向 0，模型就自动退化为恒等映射，不会比浅层更差。理解这一点，是读 ViT 的 pre-norm 残差、Swin 的窗口残差以及各类 VLM 视觉编码器的前提。

## 2. 前置知识

需要掌握二维卷积、stride、padding、通道数、BatchNorm、ReLU 和交叉熵损失。张量形状记为 $(B,C,H,W)$，$B$ 是 batch，$C$ 是通道，$H$、$W$ 是空间尺寸。对 $\mathrm{stride}=1$ 的 $3\times3$ 卷积，$\mathrm{padding}=1$ 保持 $H$、$W$ 不变；$\mathrm{stride}=2$ 时空间尺寸约减半。残差相加要求两个张量的形状完全一致，这是理解 shortcut 分支的钥匙。

BatchNorm 对每个通道在 batch 和 $H\times W$ 维度上统计均值 $\mu_B$ 与方差 $\sigma_B^2$，再归一化：

$$
\hat{x}=\frac{x-\mu_B}{\sqrt{\sigma_B^2+\varepsilon}},\qquad y=\gamma\cdot\hat{x}+\beta
$$

$\gamma$、$\beta$ 可学习。训练时用 batch 统计量并更新 running mean/var，评估时使用运行统计量。这也是推理阶段切换 `model.eval()` 的原因。卷积后接 BN 时通常设 `bias=False`，因为 BN 的 $\beta$ 已能提供偏移。

## 3. 核心概念与公式

设残差块的输入为 $x$，主分支学到的函数为 $F_\theta$，则块输出为

$$
y=F_\theta(x)+\mathrm{shortcut}(x)
$$

当输入输出通道数和空间分辨率一致时，shortcut 是恒等映射 $x$；当 $\mathrm{stride}=2$ 或通道数改变时，形状不匹配，shortcut 用 `1×1 Conv(stride=stride) + BN` 把 $x$ 投影到目标形状。记这个投影为 $W_s x$，则块输出为 $F_\theta(x)+W_s x$。

反向传播时，若忽略 BN 和激活的细节，对 $x$ 的梯度为

$$
\frac{\partial L}{\partial x}=\frac{\partial L}{\partial y}\cdot\left(I+\frac{\partial F_\theta}{\partial x}\right)
$$

括号里的 $I$ 对应恒等路径。它给梯度提供了一条不需要穿过多层非线性的直接通路，缓解深层网络的优化困难。但这不是“梯度永远不会消失”的保证：$F_\theta$ 的雅可比项仍可能很大或很小，只是恒等项提供了一个稳定的底层通路。

ResNet 原论文有两类块。BasicBlock 是两层 $3\times3$ 卷积，对应 ResNet-18/34；Bottleneck 是 $1\times1$ 卷积降维、$3\times3$ 卷积、再 $1\times1$ 卷积升维，对应 ResNet-50/101/152。降维的 $1\times1$ 让中间 $3\times3$ 卷积的计算量下降，升维的 $1\times1$ 恢复通道并增加非线性。Bottleneck 的价值在于“用更低的通道数做昂贵的 $3\times3$ 卷积”，不是单纯增加参数。

## 4. 模型结构 / 算法流程与数据流

本课的 `impl/core.py` 包含三个核心对象：`conv3x3(in_channels, out_channels, stride)` 是构造 $3\times3$ 卷积的小工厂函数；`BasicBlock` 是两层卷积加 shortcut 的残差块；`MiniResNet` 是面向 $32\times32$ 图像的教学网络。

MiniResNet 的数据流（以 $\mathrm{base\_channels}=32$ 为例）：

$(B,3,32,32)$ $\to$ stem 的 $\mathrm{conv3x3}(3\to32)+\mathrm{BN}+\mathrm{ReLU}$ $\to$ $(B,32,32,32)$

$\to$ layer1：$\mathrm{BasicBlock}(32\to32,\ \mathrm{stride}=1)$，shortcut 为 Identity $\to$ $(B,32,32,32)$

$\to$ layer2：$\mathrm{BasicBlock}(32\to64,\ \mathrm{stride}=2)$，shortcut 为 $1\times1\ \mathrm{Conv}+\mathrm{BN}$ $\to$ $(B,64,16,16)$

$\to$ layer3：$\mathrm{BasicBlock}(64\to128,\ \mathrm{stride}=2)$ $\to$ $(B,128,8,8)$

$\to$ $\mathrm{AdaptiveAvgPool2d}((1,1))$ $\to$ $(B,128,1,1)$ $\to$ flatten $\to$ $(B,128)$

$\to$ $\mathrm{Linear}(128,10)$ $\to$ logits $(B,10)$。

`BasicBlock.forward` 的顺序是：先算 `identity = shortcut(x)`，主分支做 `3×3 Conv→BN→ReLU→3×3 Conv→BN`，再相加，最后 ReLU。注意是“先卷积后相加再激活”，不是把 ReLU 放在相加之前。ResNet 用全局平均池化替代大尺寸全连接层，降低了参数量，也让任意输入尺寸更易处理；但检测、分割需要保留空间图，因此常取中间 stage 的特征金字塔，而不是只取池化后的向量。

## 5. 训练目标与推理流程

本课用交叉熵训练 10 类分类：

$$
L=-\frac{1}{B}\sum_b\log \mathrm{softmax}(\mathrm{logits}_b)[y_b]
$$

优化配置为 AdamW、学习率 2e-3、weight_decay 1e-4、batch 64、15 epochs；数据是 CIFAR-10 子集（2048 训练、512 测试）。`impl/run.py` 的 `main` 用 `evaluate` 在测试集上累计 loss 与准确率，`results.md` 报告最终 test_acc=0.5176，训练 loss 从 1.9545 降到 0.6790，测试 loss 为 1.6093。训练 loss 远低于测试 loss，说明在 2048 张图上明显过拟合；这是小数据和 15 个 epoch 下的正常现象，不应把“精度不高”直接当作残差块无效。

推理时用 `model.eval()` 固定 BN 的运行统计量，对输出取 argmax。分类头前已经全局池化，因此输入尺寸可以变化（只要网络支持）；但训练和部署通常仍固定分辨率，以保持分布一致。真实 ResNet 在 ImageNet 上还会使用数据增强、学习率调度和更深/更宽的配置，本课没有复现这些训练配方。

## 6. 关键设计取舍与常见误区

**先区分退化与过拟合。** 论文用 deep plain 网络做对照：如果深层网络的训练误差更高，就不能用“过拟合”解释，只能说明优化困难。ResNet 的对照实验是它说服力的核心，而不是“残差块在 CIFAR 上一定更高分”。

**恒等映射与投影 shortcut。** 形状相同时应使用恒等映射：它参数为零，不改变优化的“默认恒等”语义。只有形状变化时才用 $1\times1$ 投影。把 shortcut 总是写成投影会多参数，也削弱“无用时退化为恒等”的直接性。

**$1\times1$ 卷积不是万能。** 在 Bottleneck 中，$1\times1$ 的职责是降维/升维；在 shortcut 中，$1\times1$ 的职责是对齐形状。两个场景含义不同。不要混淆“减少计算”和“残差投影”。

**全局池化与空间信息。** 全局平均池化对平移更稳定、参数更少，但把空间结构压掉了。VLM 的视觉编码器通常使用预训练的 ResNet 或 ViT 中间层特征，就是因为下游需要保留一定的空间表示，而不只是一个分类向量。

**VLM 继承预训练权重的原因。** 视觉编码器在大规模图像上已经学到边缘、纹理、形状等通用特征；从零训练小数据 VLM 往往样本不足。将预训练编码器冻结或小幅微调，可以降低训练成本与数据需求，但冻结也可能限制领域适配。本课先理解 ResNet 的层级特征和残差，再读 ViT/Swin 会更顺。

**常见误区。** “残差连接解决梯度消失，所以随便加深都能变好”不成立：BN、激活、学习率、数据量都会影响可训练性；“plain 网络更深误差更大是因为过拟合”错误；“残差块一定要有 BN”不是数学必须，但实践中常见；“$1\times1$ shortcut 和 $3\times3$ 主分支必须同 stride”也需要核对，否则形状会不匹配。

## 7. 与本课机制实验的对应

`impl/core.py` 只实现残差版本：`conv3x3` 负责构造卷积，`BasicBlock` 负责主分支与 shortcut 的相加，`MiniResNet` 负责三个 stage。`impl/run.py` 的 `main` 固定设备、随机种子、数据与优化器，`evaluate` 计算测试 loss 和准确率。`impl/results.md` 给出的 308,650 参数和 51.76% 准确率，可以用来核对参数量、张量流和残差相加是否符合预期。

课程 README 的机制实验还要求“去掉 shortcut 的 plain 版本做对照，记录退化现象”。当前仓库的 `core.py` 没有提供这个开关，`results.md` 也把“对比去掉 shortcut 的 plain CNN”列为后续可做，因此不能声称已有 plain 训练曲线。要补这个对照，需要自己复制 `BasicBlock` 并把 shortcut 从加法中去掉（形状变化时仍要保证通道匹配），然后重新训练并记录训练误差随深度的变化；这属于修改代码后的扩展实验，不是当前结果。

可做的消融包括：把 shortcut 改为仅相加、去掉 projection、改变 stride、替换 BN、使用 `AdaptiveAvgPool2d` 与较大分类头的对比。报告时应同时给最佳精度、参数量、训练/测试曲线，而不只看最后一轮。

## 8. 自测与论文阅读提示

先回答：1）恒等映射与残差映射的区别是什么？2）为什么 `out = out + identity` 能给梯度提供直接路径？3）`stride=2` 时 shortcut 为什么不能直接相加？4）`bias=False` 后为什么还要 BN？5）全局平均池化相比展平 $8\times8$ 特征有什么优劣？6）如果去掉 shortcut，你会观察训练误差还是测试误差变化来识别退化？

阅读 ResNet 原文（arXiv:1512.03385）时，先看 Fig. 1 与 Table 2 的 plain/ResNet 对照，确认“退化”的证据来自训练误差；再看恒等 shortcut 与投影 shortcut 的对比、Bottleneck 的结构，最后看 CIFAR-10 系列消融和检测/分割迁移。论文中的 ImageNet 结果和本课的 toy 结果是两种规模，不能混用；本课的目的不是复现 SOTA，而是验证残差块、BN 和层级数据流是否按预期工作。读完后用三句话说明：为什么更深的 plain 网络会变差、残差连接如何缓解优化问题、以及为什么视觉编码器常继承预训练权重。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Deep Residual Learning for Image Recognition
- 作者：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
- 发表：CVPR 2016（2016）
- arXiv：<https://arxiv.org/abs/1512.03385>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

深度卷积网络把低层、中层、高层特征和分类器端到端地堆叠起来，深度本身就是表达能力的重要来源。但在 ResNet 之前，网络加深到几十层后会出现一个反直觉的现象：训练误差先饱和、随后反而升高。论文在 CIFAR-10 上比较 20 层和 56 层普通网络，在 ImageNet 上比较 18 层和 34 层普通网络，都观察到更深网络的训练误差更高，并证明这不是过拟合。过拟合表现为训练误差低而测试误差高；退化（degradation）则是训练误差本身就变高，说明优化器没能把更深的网络训练好。

这一现象不能简单归因于梯度消失或梯度爆炸：论文使用的普通网络已经带有 BatchNorm，前向信号方差非零，反向梯度范数也保持健康。真正的问题更微妙：一个浅层网络加上若干新层后，理想解是让新增层学习恒等映射、其余层复制浅层网络的参数；这样的解按构造存在，因此更深网络的理论训练误差不应高于浅层网络。但实际优化器找不到这个解。论文因此提出残差学习：不要求堆叠的非线性层直接拟合目标映射 $H(x)$，而是让它们学习残差 $F(x)=H(x)-x$，再把输入 $x$ 通过 shortcut 加回来。如果新增层无用，只需把 $F(x)$ 推向零，模型就自动退化为恒等映射，从而在优化上比“从零学出恒等映射”容易得多。

### 2. 核心贡献

第一，提出残差学习框架：把堆叠层要学习的映射改写为残差函数 $F(x)=H(x)-x$，通过 shortcut 连接实现恒等映射，从根本上改变深层网络的优化方式。第二，给出两类可扩展的残差块：两层 $3\times3$ 卷积组成的基础块（用于 ResNet-18/34），以及 $1\times1$、$3\times3$、$1\times1$ 卷积组成的瓶颈块（用于 ResNet-50/101/152）；后者在不显著增加计算量的前提下把深度扩展到 152 层。第三，系统比较恒等 shortcut、零填充 shortcut 与投影 shortcut，说明投影 shortcut 对解决退化并非必需，只在形状变化时使用即可。第四，用 ImageNet、CIFAR-10 以及 PASCAL VOC 与 COCO 目标检测、COCO 实例分割等实验证明残差网络的通用性；ImageNet 上 152 层网络比 VGG 深约 8 倍但复杂度更低，集成模型在 ImageNet 测试集上取得 3.57% 的 top-5 错误率，并获得 ILSVRC 2015 分类任务第一名。论文还报告了 ImageNet 检测、ImageNet 定位、COCO 检测和 COCO 分割等赛道的优异成绩。

### 3. 方法与结构

残差块的基本形式是

$$
y=F_\theta(x)+x
$$

其中 $F_\theta$ 是主分支学习到的残差函数。若输入输出形状完全相同，shortcut 是参数为零的恒等映射；若通道数改变或空间尺寸因 stride 减半，则用带 stride 的 $1\times1$ 卷积加 BatchNorm 做投影，使形状对齐：

$$
y=F_\theta(x)+W_s x
$$

论文比较了三种方案：A 用零填充补齐新维度的恒等 shortcut，所有 shortcut 不带参数；B 只在维度增加时使用投影 shortcut，其余为恒等；C 所有 shortcut 都是投影。实验表明三种方案都明显优于普通网络，B 略好于 A，C 略好于 B，但 C 引入了 13 个额外的投影 shortcut，增加参数量和显存访问，所以论文主要采用 B（在部分早期对照中使用 A 以保持参数量一致）。

基础块的主分支是“$3\times3$ 卷积、BN、ReLU、$3\times3$ 卷积、BN”，相加后再经 ReLU。瓶颈块把主分支改成“$1\times1$ 卷积降维、$3\times3$ 卷积、$1\times1$ 卷积升维”：例如输入 256 维先降到 64 维做 $3\times3$ 卷积，再升回 256 维，使昂贵的 $3\times3$ 卷积在低维上执行。对瓶颈块而言，恒等 shortcut 尤其重要；若把 shortcut 也换成投影，由于 shortcut 连接的是两个高维端点，时间和模型规模都会大约翻倍。

反向传播的角度可以写成

$$
\frac{\partial L}{\partial x}=\frac{\partial L}{\partial y}\left(I+\frac{\partial F_\theta}{\partial x}\right)
$$

括号中的 $I$ 对应恒等通路，梯度可以不经过多层非线性直接回传，这为深层优化提供了更稳定的路径；但残差分支的雅可比仍可能放大或缩小梯度，因此论文谨慎地表示，实验证明残差网络更容易优化，并没有宣称残差连接能保证梯度永不消失。论文还分析各层响应的标准差，发现残差网络的响应通常比普通网络更小，说明许多层确实学到了接近恒等的变换。

整体结构是：图像先经过卷积 stem，随后若干个 stage，每个 stage 由若干残差块组成，stage 之间用 stride 为 2 的块把空间尺寸减半、通道数加倍；分类时用全局平均池化得到特征向量再接全连接层。BatchNorm 在训练时使用当前 batch 统计量并维护运行均值与方差，在推理时切换为运行统计量，这一点也是后来所有残差骨干和视觉语言模型视觉编码器共享的实现细节。全局平均池化替代了大尺寸全连接，既减少参数，也便于在检测、分割任务中保留中间 stage 的空间特征图。

### 4. 数据、训练与实验设置

ImageNet 2012 分类实验使用约 128 万张训练图像、5 万张验证图像和 1000 个类别，输入为 $224\times224$ 的随机裁剪，采用随机水平翻转等标准增强；优化器为 SGD，动量 0.9，权重衰减 $10^{-4}$，批大小 256，初始学习率 0.1，并在误差进入平台时把学习率除以 10，网络使用 BatchNorm、不使用 dropout。论文在 10-crop 测试设置下报告 top-1/top-5 错误率（Table 2、Table 3），并以单模型验证集结果（Table 4）和集成测试集结果（Table 5）与 VGG、GoogLeNet、PReLU 网络、BN-Inception 等对比。对照设置包括：18 与 34 层普通网络和残差网络；ResNet-34 的 A/B/C 三种 shortcut；从 ResNet-34 到使用瓶颈块的 ResNet-50/101/152；以及遮挡 depth/width 的扩大。

CIFAR-10 实验使用 5 万张训练图像和 1 万张测试图像，共 10 类，输入为 $32\times32$ 像素并减去逐像素均值。网络形式为 $6n+2$ 个加权层，三组特征图尺寸为 32、16、8，每组有 $2n$ 层，通道数依次是 16、32、64；$n$ 取 3、5、7、9 得到 20、32、44、56 层，另外训练 110 层和 1202 层变体。训练使用动量 0.9、权重衰减 $10^{-4}$、批大小 128（两张 GPU）、学习率 0.1 并在 32k、48k 迭代时除以 10、共 64k 迭代，前向加 BN、无 dropout，输入先四周各补 4 像素再随机裁剪并翻转。110 层网络还使用了 0.01 学习率预热以避免初始阶段不收敛。检测与实例分割实验则把 ResNet-101 等作为骨干接入 Faster R-CNN，在 PASCAL VOC 2007/2012 与 COCO 上评估目标检测和实例分割；论文还报告了 ImageNet 检测与定位赛道的成绩。这些实验用来检验深度残差特征向密集预测与定位任务的迁移，而不是单独的语义分割研究。

### 5. 主要结果与证据

ImageNet 的 Table 2 是最关键的退化证据：plain-18 的 top-1/top-5 错误率为 27.94%/9.33%，plain-34 反而升到 28.54%/10.02%；给相同结构加上残差 shortcut 后，ResNet-18 为 27.88%/9.33%，ResNet-34 降到 25.03%/7.76%，34 层比 18 层提升约 2.8 个百分点。论文同时画出了训练与验证误差曲线：plain-34 在整个训练过程中训练误差都高于 plain-18，而 ResNet-34 的训练误差低于 ResNet-18，这同时排除了“过拟合”和“信号消失”的简单解释。Table 3 中 ResNet-34 的 A/B/C 方案分别为 25.03%/7.76%、24.52%/7.46%、24.19%/7.40%，说明投影并非解决退化的必要条件，只在需要对齐形状时使用最划算。

更深的瓶颈网络继续提高精度：单模型 ResNet-50、ResNet-101、ResNet-152 在 ImageNet 验证集上的 top-1/top-5 错误率分别为 20.74%/5.25%、19.87%/4.60%、19.38%/4.49%；由六个不同深度模型组成的集成在测试集上把 top-5 错误率降到 3.57%，获得 ILSVRC 2015 分类第一。CIFAR-10 上，普通 110 层网络的误差高于 60% 而无法显示，残差网络则随深度增加稳定提升，ResNet-110 的最好/平均测试误差达到 6.43%/6.61%（标准差 0.16%）；但 1202 层网络的测试误差为 7.93%，训练误差极低而测试误差变差，说明过深的残差网络仍会过拟合。检测方面，更深的残差表示在 COCO 上带来约 28% 的相对提升；检测与实例分割实验也支持“深度特征对定位和密集预测有用”的结论。

### 6. 局限与影响

ResNet 的局限首先在于：论文对退化给出了清晰的构造性解释和大量经验证据，但并未从理论上完整证明“为什么残差连接让优化器更容易找到好解”；梯度公式提供的是直观通路，而不是优化收敛的充分条件。其次，BatchNorm 与残差连接共同作用，单独去掉 BN 时残差网络的行为可能不同；极深模型（如 CIFAR-10 的 1202 层）会过拟合，110 层网络还需要学习率预热才能收敛，说明深度并不是无代价的。第三，瓶颈块与 shortcut 投影会降低参数量，但仍增加实现复杂度和显存访问；全局平均池化对平移更稳定，却压缩了空间结构，检测分割必须取中间层特征。最后，论文的 ImageNet 训练配方、检测框架与评测协议具有时代和任务特定性，不能把“残差一定使任意更深网络更好”当作普遍规律。

影响方面，残差连接与残差块成为现代深度网络的基本组件：ResNeXt、DenseNet、Inception-ResNet、pre-activation ResNet 等都直接发展自这一思想；后来的 Vision Transformer 在每层注意力和 MLP 外也使用残差连接，只是把归一化位置改成了 pre-norm。对视觉语言模型而言，ResNet 与 ViT/Swin 都是常用预训练视觉编码器来源；理解 shortcut 的形状对齐、BN 的训练/推理差异和分层特征，有助于理解 VLM 为何通常复用预训练视觉骨干，以及为什么在检测、定位和文档任务中需要保留中间层或多尺度特征。论文在 ImageNet 上的强结果与课程里 2048 张 CIFAR-10 子集上的小规模实验（308,650 参数、51.76% 准确率）不可混为一谈，后者只验证残差块、BN 和数据流是否正确实现。

### 7. 阅读路线与思考题

建议先看摘要和引言中的退化现象，再看 Figure 1 与 Figure 4 的普通网络/残差网络训练曲线，确认“更深普通网络训练误差也更高”是问题的核心；然后精读残差块公式、A/B/C 三种 shortcut 方案、瓶颈块与 Fig. 5；接着看 Table 2、3、4、5 的 ImageNet 对照和 CIFAR-10 分析；最后看 PASCAL VOC/COCO 检测与实例分割迁移和 ILSVRC、COCO 2015 的结果。读的时候把论文的 ImageNet/CIFAR-10 数字与课程 `impl/` 的小规模实验分开，不要把 toy 准确率当作论文结果。

思考题：1）退化与过拟合的区别是什么，为什么训练误差能帮助区分？2）为什么“更深的网络存在恒等映射解”反而说明优化有问题？3）恒等 shortcut 为什么让学习恒等映射更容易？4）梯度公式中的恒等项能保证梯度不消失吗，论文为什么谨慎地不这么说？5）A、B、C 三种 shortcut 方案各自增加什么参数量，为什么最终采用只在维度变化时投影的方案？6）瓶颈块的两层 $1\times1$ 卷积各自承担什么职责，为什么恒等 shortcut 对瓶颈尤其重要？7）BatchNorm 在训练与推理阶段有什么不同？8）CIFAR-10 上 110 层与 1202 层的结果说明了什么？9）ResNet 的分层特征为什么适合做检测/分割骨干？10）如果把 ResNet 作为视觉语言模型的视觉编码器，冻结预训练权重与端到端微调各有什么取舍？

## 官方资源

- [原始实现（Caffe）](https://github.com/KaimingHe/deep-residual-networks)
- [技术文档（torchvision 模型）](https://pytorch.org/vision/stable/models.html)

## 学习仓库与补充资料

- [timm（PyTorch Image Models）](https://github.com/huggingface/pytorch-image-models)
- [pytorch-cifar 小项目合集](https://github.com/kuangliu/pytorch-cifar)

## 读完要能回答

1. “退化”与“过拟合”有什么区别？ResNet 论文用什么实验区分二者？
2. 残差块的恒等映射为什么让极深网络更容易优化？
3. Bottleneck 结构中 1×1 卷积的作用是什么？
4. ResNet 和 VGG/Plain CNN 的核心差别是什么？
5. 为什么 VLM 的视觉编码器经常继承 ResNet 或 ViT 的预训练权重？

## 机制实验（本地可跑）

用 torchvision 在 CIFAR-10 上训练 ResNet-18；再自己实现一个去掉 shortcut 的 plain 版本做对照。记录最佳精度、参数量、训练曲线和退化现象。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：41 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票](../../../electives/06-reasoning/41-multimodal-reasoning/README.md) · [下一站：43 · Swin Transformer →](../43-swin-transformer/README.md)
