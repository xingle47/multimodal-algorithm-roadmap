# Seed1.5-VL 最小实现：原生分辨率 Patch + Sparse MoE

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Seed1.5-VL 的关键词是原生分辨率 SeedViT、MoE 语言模型和超大规模多模态预训练。本课实现两个可落地的小组件：**任意长宽比的 patch token 化**和**每个 token 只激活 top-2 专家的 Sparse MoE**。

## 1. 一句话理解

原生分辨率意味着不把图片强行缩放到固定方形；不同长宽比产生不同数量的 patch token，模型仍能处理。MoE 则把 FFN 拆成多个专家，每个 token 只走其中 top-k 个，从而在不增加激活计算的情况下扩大总参数量。

## 2. 数据流

```text
32x32   → PatchEmbed(4x4) → 8x8=64 tokens
24x32   → PatchEmbed(4x4) → 6x8=48 tokens

两者共用：
  加 2D sincos 位置编码
  → TransformerEncoderLayer × 2
  → SparseMoE(top_k=2, experts=4)
  → mean pooling → Linear(64,10)
```

## 3. 为什么用原生分辨率和 MoE

### 3.1 原生分辨率

固定 resize 会让宽图变窄、文字变小、长宽比失真。保留原图比例和分辨率的 patch 网格可以保留更多细节，也让 OCR/图表任务更自然。

### 3.2 为什么 token 数会变化

图像宽高不同，`Conv2d(patch=4, stride=4)` 得到的网格大小也不同。因此模型的位置编码和 attention 必须支持任意 token 数；本课用归一化 2D sincos 位置编码。

### 3.3 为什么用 Sparse MoE

MoE 的总参数量可以很大，但每个 token 只走 top-k 个专家，激活计算远小于总参数。Seed1.5-VL 的语言侧用 MoE 在较大总参数下控制推理成本。

## 4. 核心函数

### 4.1 `PatchEmbed`

4×4 卷积，支持任意 H×W；不同图像尺寸会自动得到不同数量的 token。

### 4.2 `SparseMoE`

- router 给每个 token 打分；
- 选 top-2 专家并归一化 gate；
- 对每个专家只计算被分到的 token；
- 加权求和。

### 4.3 `MiniSeedVL`

PatchEmbed → 2D sincos → 2 层 Transformer → SparseMoE → 池化分类。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 两种分辨率：32×32（64 token）和 24×32（48 token）。
- 模型：`MiniSeedVL(d_model=64, n_heads=4, n_layers=2)`，137,422 参数。
- MoE：4 个专家，每个 token 激活 top-2。
- 训练：AdamW，lr=2e-3，batch=64，10 epochs。
- 结果：`acc32=0.3770`，`acc24x32=0.3906`，耗时 23.78s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 同一个参数集可以处理 64 个和 48 个 token 的输入。
- 24×32 的准确率略高，但这可能来自 token 数、正则化和小数据集噪声，不应过度解释。
- 137k 参数、4 个专家只是 MoE 的 toy 版本；Seed1.5-VL 使用更大总参数和只激活约 20B 的 MoE。

## 7. 与官方实现的差异

- 官方 SeedViT 支持真正任意长宽比和更高分辨率；
- 官方语言侧使用大规模 MoE，并有 3T tokens 预训练数据；
- 本课只实现 MoE 的 top-k 路由和原生分辨率 patch token 接口；
- 没有实现图像、视频、GUI、游戏统一序列建模和大规模训练。

本地官方代码：`courses/case-library/02-vlm-families/59-seed1.5-vl/code/Seed1.5-VL/`；项目页面：<https://seed.bytedance.com/tech/seed1_5_vl>。

## 8. 自测问题

1. 原生分辨率为什么能减少 OCR/图表信息损失？
2. 不同尺寸图像会产生不同数量的 visual token，模型要改什么？
3. MoE 的总参数量和每个 token 的激活参数量有什么区别？
4. 为什么需要 router？
5. top-2 路由的 gate 为什么要归一化？
6. 如果所有 token 都路由到同一个专家，会发生什么？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\59-seed1.5-vl\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 PaliGemma](../../58-paligemma/README.md) · [下一课 Kimi-VL](../../60-kimi-vl/README.md)。
