# Kimi-VL 最小实现：MoonViT 的 2D RoPE

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Kimi-VL 的 MoonViT 使用原生分辨率和 2D RoPE 处理可变尺寸图像。本课实现行/列两段旋转位置编码，并在 32×32 与 24×32 输入上训练同一个模型。

## 1. 一句话理解

Kimi-VL 的 MoonViT 不强行把图像 resize 到固定分辨率，而是用 2D RoPE 给每个 patch 注入行列位置，让 attention 直接感知二维空间；语言侧再配合 MoE 以较少激活参数运行。

那本课为什么不实现 MoE？
因为 `25 Seed1.5-VL` 已经实现 Native resolution + top-2 Sparse MoE；本课聚焦另一个核心机制：MoonViT 的 2D RoPE。

## 2. 数据流

```text
32x32  → PatchEmbed(4x4) → 8x8=64 tokens
24x32  → PatchEmbed(4x4) → 6x8=48 tokens

每个 token 有 (row, col) 坐标
  → 2D RoPE 给 Q/K 加行、列旋转
  → RoPEBlock × 2
  → mean pooling → Linear(64,10)
```

## 3. 为什么用 2D RoPE

### 3.1 为什么不用固定位置表

原生分辨率图像的 patch 网格大小可变。固定长度位置表无法覆盖任意 H×W，2D RoPE 直接根据行列坐标生成旋转角，不需要固定长度位置表。

### 3.2 为什么行和列分开编码

2D RoPE 把 head 维度分成两段：一段使用行坐标，另一段使用列坐标。这样 attention 同时知道两个 token 的行差和列差。

### 3.3 为什么旋转 Q/K

RoPE 的旋转只改变 token 向量的相位，不改变模长。因此注意力分数能反映相对位置，同时保留内容相似度。

## 4. 核心函数

### 4.1 `RoPE2D._rotate_axis`

对 head 的一个轴段使用 `x*cos + rotate_half(x)*sin`，角度由行列坐标和频率计算。

### 4.2 `RoPE2DAttention`

- QKV 投影；
- Q/K 按 `(row, col)` 分别旋转；
- 点积注意力。

### 4.3 `MiniKimiVL`

PatchEmbed → 从图像尺寸构造行列坐标 → 2 层 RoPEBlock → mean pooling → 分类。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 分辨率：32×32（64 token）和 24×32（48 token）。
- 模型：`MiniKimiVL(d_model=64, n_heads=4, n_layers=2)`，70,858 参数。
- RoPE：每头 16 维，行/列各 8 维。
- 训练：AdamW，lr=2e-3，batch=64，10 epochs。
- 结果：`acc32=0.3965`，`acc24x32=0.4277`，耗时 19.75s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 同一个模型能处理 64 token 和 48 token 的输入，说明 2D RoPE 不依赖固定位置表。
- 24×32 的准确率略高，可能与 token 数、正则化和随机性有关；不能直接推导出“更少 token 更好”。
- 本课没有实现 Kimi-VL 的 MoE、长上下文和 Agent 评测；MoonViT 的 2D RoPE 与 native resolution 是本课的核心。

## 7. 与官方实现的差异

- 官方 MoonViT 使用更大模型和更复杂的预训练配方；
- 官方语言侧使用 MoE 和长上下文；
- 本课用小型 Transformer + 分类头；
- 没有真实多图/视频 Agent 任务。

本地官方代码：`courses/case-library/02-vlm-families/60-kimi-vl/code/Kimi-VL/`；项目：<https://github.com/MoonshotAI/Kimi-VL>。

## 8. 自测问题

1. 2D RoPE 与 1D RoPE 的区别是什么？
2. 2D RoPE 为什么不需要固定长度位置表？
3. 行、列位置如何分配 head 维度？
4. 原生分辨率为什么对 OCR 和文档任务重要？
5. RoPE 与 sincos 绝对位置编码的差别是什么？
6. MoE 语言侧如何降低激活计算量？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\60-kimi-vl\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Seed1.5-VL](../../59-seed1.5-vl/README.md) · [下一课 Flamingo](../../../../required/03-vision-multimodal/14-flamingo/README.md)。
