# ViT 最小实现：把图像变成 token 序列

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现：patch 卷积嵌入 → cls token → 可学习位置编码 → Transformer encoder → 分类头。

## 1. 一句话理解

ViT 把图像按 patch 切开，每个 patch 当作一个“词”，再用 Transformer 处理这条 token 序列。

## 2. 是什么

```text
image (B,3,32,32)
  → Conv2d(kernel=P, stride=P)  # 无重叠 patch 投影
  → (B, d_model, 8, 8)
  → flatten + transpose
  → patch tokens (B, 64, d_model)
  → prepend [CLS] token
  → add positional embedding
  → Transformer encoder × N
  → 取 [CLS] 的表示 → Linear → classes
```

## 3. 为什么这样设计

### 3.1 图像为什么要切 patch

Transformer 原本面向 token 序列。把 H×W 图像切成 P×P 的 patch，每个 patch 线性投影成一个向量，就得到了长度为 `(H/P)×(W/P)` 的序列。

`nn.Conv2d(..., kernel_size=P, stride=P)` 刚好实现了“无重叠 patch 线性投影”，比手动 reshape 更清晰。

### 3.2 为什么要有 [CLS] token

`[CLS]` 是一个可学习的特殊 token，拼在图像 patch token 最前面。经过多层自注意力后，它汇聚整条序列的信息，最后只取它的表示做分类，类似 BERT。

### 3.3 为什么需要位置编码

自注意力本身不知道 patch 在图像中的位置。这里使用可学习位置编码 `pos_embed`，每个 token 位置一个向量。

### 3.4 ViT 与 ResNet 的关键差别

- ResNet：卷积核先验 + 局部感受野，数据效率高；
- ViT：全局注意力 + 更弱先验，在大规模预训练后才发挥优势；
- 所以在只有 2048 张图的 CIFAR 子集上，ViT 往往比 ResNet 弱，这不是代码错了，而是数据规模问题。

## 4. 数据流与形状

以 `image_size=32, patch_size=4, d_model=64` 为例：

| 位置 | 形状 |
|---|---|
| 输入图像 | `(B, 3, 32, 32)` |
| patch 卷积输出 | `(B, 64, 8, 8)` |
| flatten 后 | `(B, 64, 64)` |
| 拼上 cls token | `(B, 65, 64)` |
| 加位置编码 | `(B, 65, 64)` |
| 2 个 ViTBlock 后 | `(B, 65, 64)` |
| 取 cls token | `(B, 64)` |
| 分类头 | `(B, 10)` |

## 5. 核心函数：是什么 / 为什么 / 怎么做

### 5.1 `PatchEmbedding`

- **是什么**：把图像映射成 patch token。
- **为什么**：Transformer 需要序列输入。
- **怎么做**：`Conv2d(kernel=P, stride=P)`；`flatten(2)` 合并空间维；`transpose(1,2)` 变成 `(B,N,C)`。

### 5.2 `ViTBlock`

- **是什么**：pre-norm Transformer encoder block。
- **为什么**：让所有 patch token 相互注意，建模全局关系。
- **怎么做**：
  - `LayerNorm → nn.MultiheadAttention(h,h,h) → residual`
  - `LayerNorm → MLP → residual`
  - 使用 `batch_first=True` 和 `need_weights=False`；
  - 这里复用 PyTorch 自带 `nn.MultiheadAttention`，因为注意力细节已经在 01 课手写过。

### 5.3 `MiniViT`

- **是什么**：最小 ViT。
- **为什么**：验证 patch embedding、cls token、位置编码和 Transformer encoder 的数据流。
- **怎么做**：拼接 cls token → 加位置编码 → 堆叠 block → 取 cls 输出 → 分类。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniViT(image_size=32, patch_size=4, d_model=64, n_heads=4, n_layers=2, dropout=0.1)`。
- 参数：75,082；patch token 数：64（另有 1 个 cls token）。
- 优化：AdamW，lr 2e-3，batch 64，15 epochs。
- 结果：`test_acc=0.3984`，`test_loss=1.6637`，耗时 16.93s。
- 对照：同一数据上 MiniResNet 为 `test_acc=0.5176`。

完整输出见 [results.md](results.md)。

## 7. 如何解释这个结果

ViT 在这个小数据实验上低于 ResNet，符合预期：

- ViT 缺少卷积的局部性/平移先验；
- 2048 张图对于从零训练 ViT 来说太少；
- 原论文的 ViT 需要在大规模图像数据上预训练，再迁移到下游任务；
- 这正好说明“模型结构优劣取决于数据规模与预训练条件”，不是越新越好。

## 8. 与原论文的差异

- 原论文用 16×16 patch、更大的 d_model、ImageNet-21k/JFT 预训练；
- 本实现用 4×4 patch，是为了在 32×32 的 CIFAR 图上有足够的 patch 数；
- 没有预训练、没有大规模数据、没有复杂增强；
- 仅用于理解 ViT 的结构，不用于比较 SOTA 精度。

## 9. 读后自测

1. patch 卷积和 `Linear` 投影在数学上为什么等价？
2. 为什么用 cls token 而不是全局池化？
3. 位置编码的形状为什么是 `(1, N+1, C)`？
4. `batch_first=True` 改变了什么？
5. 为什么 ViT 在小数据上通常不如 ResNet？
6. `nn.MultiheadAttention` 中 Q/K/V 的投影在哪里？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\07-vit\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 ResNet](../../../../case-library/01-vision-backbones/42-resnet/README.md) · [下一课 Swin](../../../../case-library/01-vision-backbones/43-swin-transformer/README.md)。
