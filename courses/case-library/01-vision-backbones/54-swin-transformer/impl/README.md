# Swin Transformer 最小实现：窗口注意力 + 移位窗口

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现 Swin 的两个核心：**窗口内注意力**和**移位窗口（shifted window）**，并做一个两阶段的层级小模型。

## 1. 一句话理解

ViT 的每个 token 和所有 token 做注意力，计算量随图像大小平方增长。Swin 把注意力限制在局部窗口里，再在下一层把窗口“错开”，让信息跨窗口流动。

## 2. 是什么

```text
image (B,3,32,32)
  → PatchEmbed(4x4)              (B,8,8,48)
  → SwinBlock(window=4, shift=0)
  → SwinBlock(window=4, shift=2)
  → PatchMerging                   (B,4,4,96)
  → SwinBlock(window=2, shift=0)
  → SwinBlock(window=2, shift=1)
  → global average pooling        (B,96)
  → Linear(96,10)
```

每个 `SwinBlock` 都是：

```text
x → LayerNorm → (可选循环移位) → 窗口切分 → WindowAttention → 窗口还原 → (可选回移) → 加残差
  → LayerNorm → MLP → 加残差
```

## 3. 为什么这样设计

### 3.1 为什么用窗口注意力

全图自注意力的复杂度是 `O((HW)²)`。窗口大小 `w` 固定时，每个窗口的 token 数只有 `w²`，窗口注意力总复杂度约 `O(HW·w²)`；图像越大越省。

### 3.2 为什么要移位窗口

如果每层都只在固定窗口内注意，不同窗口之间永远不发生信息交换。Swin 在第 2 个 block 把特征图循环平移半个窗口，再切窗口。这样上一层的窗口边界被“错开”，新窗口可以跨到原来的邻居区域。

### 3.3 移位后为什么需要 mask

循环移位会让原本不相邻的区域被卷到同一个窗口里。如果不加 mask，它们会互相注意，破坏空间局部性。因此 `compute_mask` 给每块区域一个编号，在 softmax 前把“不同编号”的注意力位置设为 `-100`。

### 3.4 为什么要 PatchMerging

Swin 是层级式视觉 backbone：空间尺寸逐级减半、通道逐级加倍。它像 CNN 的 stage 一样产生多尺度特征，因此更适合检测/分割，也更接近 VLM 中常见的视觉 backbone。

## 4. 数据流与形状

| 位置 | 形状 |
|---|---|
| 输入 | `(B,3,32,32)` |
| PatchEmbed | `(B,8,8,48)` |
| Stage 1（window=4） | `(B,8,8,48)` |
| PatchMerging | `(B,4,4,96)` |
| Stage 2（window=2） | `(B,4,4,96)` |
| 全局池化 | `(B,96)` |
| 分类头 | `(B,10)` |

窗口切分把一个窗口变成 `w²` 个 token，例如 `(B,8,8,48)`、`w=4` 会变成 `(4B,16,48)`。

## 5. 核心函数：是什么 / 为什么 / 怎么做

### 5.1 `window_partition` / `window_reverse`

- **是什么**：把 `(B,H,W,C)` 切成窗口，再把窗口拼回去。
- **为什么**：让每个窗口独立做注意力。
- **怎么做**：用 `view` 拆开 H/W，再 `permute` 把窗口数提前；`window_reverse` 做逆变换。

### 5.2 `WindowAttention`

- **是什么**：窗口内多头自注意力。
- **为什么**：计算复杂度从全图平方降到局部窗口。
- **怎么做**：QKV 线性投影 → 多头 reshape → 点积缩放 → 加相对位置偏置 → mask → softmax → 加权 V → 输出投影。

### 5.3 `SwinBlock`

- **是什么**：带可选移位的窗口注意力 block。
- **为什么**：移位实现跨窗口信息交流。
- **怎么做**：`torch.roll` 移位 → `window_partition` → Attention → `window_reverse` → 反向 `torch.roll`，再加残差和 MLP。

### 5.4 `PatchMerging`

- **是什么**：2×2 空间合并。
- **为什么**：形成层级特征金字塔。
- **怎么做**：把偶/奇行列的四组特征拼在通道维，LayerNorm 后线性降维到 2C。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniSwin`，210,220 参数，两阶段，窗口 4 → 2。
- 训练：AdamW，lr=2e-3，batch=64，15 epochs。
- 结果：`test_acc=0.3906`，`test_loss=1.7993`，耗时 19.41s。
- 完整输出：[results.md](results.md)。

## 7. 结果如何解释

- 准确率 39.06%，显著高于随机 10%，说明窗口注意力和移位窗口的代码路径有效。
- 但低于同数据的 ResNet（51.76%）。原因包括：数据只有 2048 张；Swin 从零训练；没有 ImageNet 预训练；模型只有两个 stage。
- 这个实验的目标是验证 Swin 的核心结构，而不是复现 86.4M 参数的 Swin-Base 在 ImageNet 的结果。

## 8. 与原论文/官方实现的差异

- 原论文有 4 个 stage、更多 block、窗口大小和嵌入维度按阶段变化；
- 本实现只保留两个 stage，窗口 4 和 2，通道 48 和 96；
- 没有 dropout path、没有相对位置偏置的复杂初始化、没有预训练；
- 为了 32×32 的 CIFAR 图，patch size 使用 4，而原论文常从 4×4 patch 开始，但后续分辨率更大。

官方源码：<https://github.com/microsoft/Swin-Transformer>。本地官方源码目录：`courses/case-library/01-vision-backbones/54-swin-transformer/code/Swin-Transformer/`。

## 9. 自测问题

1. 窗口注意力的计算复杂度为什么比全图注意力低？
2. 为什么第二个 block 要移位？
3. 移位后 mask 的作用是什么？如果把 mask 去掉，模型会学到什么错误行为？
4. `window_reverse` 的 `view` 和 `permute` 分别在恢复什么维度？
5. PatchMerging 为什么能同时降低分辨率、增加通道？
6. Swin 为什么比普通 ViT 更适合检测和分割？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\01-vision-backbones\54-swin-transformer\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 ViT](../../../../required/03-vision-multimodal/08-vit/README.md) · [下一课 CLIP](../../../../required/03-vision-multimodal/11-clip/README.md)。
