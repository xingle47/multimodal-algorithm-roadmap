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
- [论文原文与阅读提示](paper/README.md)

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

## 原始论文

- **标题**：Deep Residual Learning for Image Recognition
- **作者**：Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
- **发表**：CVPR 2016（2016）
- **arXiv**：[abs/1512.03385](https://arxiv.org/abs/1512.03385)
- **PDF**：[arxiv.org/pdf/1512.03385](https://arxiv.org/pdf/1512.03385)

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

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：41 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票](../../../electives/06-reasoning/41-multimodal-reasoning/README.md) · [下一站：43 · Swin Transformer →](../43-swin-transformer/README.md)
