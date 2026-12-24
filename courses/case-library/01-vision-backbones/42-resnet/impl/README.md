# ResNet 最小实现：残差连接到底解决了什么

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 核心是 `BasicBlock`：两层卷积 + BatchNorm + 一个“加回原输入”的 shortcut。

## 1. 一句话理解

普通 CNN 让每一层直接学目标映射 `H(x)`；ResNet 让网络学“在输入上还差多少”，即 `F(x) = H(x) - x`，最后输出 `F(x) + x`。

## 2. 是什么

一个残差块的主分支是：

```text
x → 3x3 Conv → BN → ReLU → 3x3 Conv → BN → (+ shortcut(x)) → ReLU
```

当分辨率或通道数改变时，shortcut 不是恒等映射，而是一个 `1×1 Conv + BN`，把形状对齐。

## 3. 为什么这样设计

### 3.1 为什么需要 shortcut

深层网络会出现“退化”：层数增加后，训练误差也可能变差。这不是简单的过拟合，而是优化困难。ResNet 让网络学习残差 `F(x)=H(x)-x`：

- 如果额外层没有学到有用东西，只需把 `F(x)` 推近 0，网络至少不会比浅层更差；
- 恒等路径让梯度可以直接回传，缓解深层梯度消失；
- 残差块更容易优化，因此可以堆得更深。

### 3.2 为什么 downsample 的 shortcut 要用 1×1 卷积

如果 `stride=2`，主分支的空间尺寸减半；如果通道数也变化，原输入的形状就不匹配，不能直接相加。于是用 `1×1 Conv(stride=stride) + BN` 把原输入投到相同形状。

### 3.3 为什么卷积后面接 BatchNorm

`nn.Conv2d(..., bias=False)` 后接 `nn.BatchNorm2d`：

- BN 对每个通道在 batch、H、W 上做归一化，稳定激活分布；
- 卷积层不需要 bias，因为 BN 自带可学习的偏移；
- 训练时 BN 更新 running mean/var，评估时使用运行统计量。

## 4. 数据流与张量形状

输入 `(B, 3, 32, 32)`，以 `base_channels=32` 为例：

```text
(B,3,32,32)
  │ conv3x3(3→32) + BN + ReLU
  ▼
(B,32,32,32)  stem
  │ layer1: BasicBlock(32→32, stride=1)
  ▼
(B,32,32,32)
  │ layer2: BasicBlock(32→64, stride=2)，shortcut 用 1x1 Conv
  ▼
(B,64,16,16)
  │ layer3: BasicBlock(64→128, stride=2)
  ▼
(B,128,8,8)
  │ AdaptiveAvgPool2d((1,1))
  ▼
(B,128,1,1)
  │ flatten(1)
  ▼
(B,128)
  │ Linear(128,10)
  ▼
logits (B,10)
```

## 5. 核心函数：是什么 / 为什么 / 怎么做

### 5.1 `conv3x3`

- **是什么**：构造 3×3、padding=1、可选 stride 的卷积。
- **为什么**：把卷积的重复参数集中起来，避免每处手写 `kernel_size/padding`。
- **怎么做**：返回 `nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)`。

### 5.2 `BasicBlock`

- **是什么**：两层 3×3 卷积的残差块。
- **为什么**：让网络学习残差，便于优化。
- **怎么做**：
  1. 保存 `identity = shortcut(x)`；
  2. 主分支做 `Conv → BN → ReLU → Conv → BN`；
  3. `out = out + identity`；
  4. 最后过 ReLU。

### 5.3 `MiniResNet`

- **是什么**：一个很小的 ResNet 变体。
- **为什么**：在 CIFAR-10 小图上快速验证残差块和梯度流。
- **怎么做**：stem + 三个残差阶段 + 全局平均池化 + 线性分类头。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 张训练、512 张测试（来自 HF 的 `uoft-cs/cifar10`）。
- 模型：`MiniResNet(num_classes=10, base_channels=32)`，308,650 参数。
- 优化：AdamW，`lr=2e-3`，`weight_decay=1e-4`，batch size 64，15 epochs。
- 设备：RTX 5090，项目 `.venv`。
- 结果：`test_acc=0.5176`，`test_loss=1.6093`，总耗时 17.21s；训练 loss 降到 0.6790，明显低于测试 loss，说明小数据上过拟合。
- 完整输出：[results.md](results.md)。

注意：在只有 2048 张训练图的 CIFAR 子集上训练 15 epoch，最重要的不是绝对精度，而是观察：

1. 残差块的前向/反向是否能正常跑通；
2. loss 是否下降；
3. 训练集和测试集之间是否出现明显泛化差距。

## 7. 与原论文的差异

- 原论文是 ImageNet 上的 18/34/50/101/152 层 ResNet，本实现只有三个残差阶段；
- 原论文采用 7×7 stem + max pool；CIFAR 图很小，这里用 3×3 stem；
- 为了教学只放了一个 block per stage；
- 没有数据增强、学习率调度、Label Smoothing 和大规模训练配方。

这仍然是 ResNet 的核心：**残差连接 + 恒等/投影 shortcut + 堆叠卷积块**。

## 8. 为什么还要学这个

后面所有 VLM 的视觉编码器（ViT、Swin、InternViT、SigLIP 系列）都在讨论“视觉特征怎么提取、怎么对齐、怎么缩放”。ResNet 是理解 residual、BatchNorm、感受野和层级特征的最短入口。

## 9. 读后自测

1. 恒等映射和残差映射的差别是什么？
2. 为什么 `out = out + identity` 能缓解梯度消失？
3. `stride=2` 时 shortcut 为什么不能直接相加？
4. `bias=False` 之后为什么要接 BN？
5. `AdaptiveAvgPool2d((1,1))` 相比展平 8×8 特征有什么优势？
6. 如果去掉 shortcut 做一次对照，训练曲线可能有什么变化？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\01-vision-backbones\42-resnet\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [下一课 ViT](../../../../required/03-vision-multimodal/07-vit/README.md) · [RTX 5090 环境](../../../../../docs/rtx5090-setup.md)。
