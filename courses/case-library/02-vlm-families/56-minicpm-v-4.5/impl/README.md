# MiniCPM-V 4.5 最小实现：3D-Resampler 时空 token 压缩

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> MiniCPM-V 4.5 的卖点之一是图像-视频统一的 **3D-Resampler**：把多帧视频的时空 patch token 压缩成固定数量的视觉 token。本课实现其最小版本。

## 1. 一句话理解

3D-Resampler 同时压缩空间与时间：视觉 token 带有空间二维位置，也带有帧编号（时间）位置；一组可学习 query 对所有帧的所有 patch 做 cross-attention，得到固定 Q 个 token。

## 2. 数据流

```text
视频 (B,T,3,32,32)
  → 每帧 PatchEmbed(4x4)               (B,T,64,64)
  → 加 2D spatial sincos 位置
  → 加 帧编号 temporal embedding
  → T*64 个时空 token
  → Resampler3D:
      学习到的 Q=16 个 query
      query → 帧 token 的 cross-attention
  → (B,16,64) → mean → Linear(64,10)
```

本实验用 2 帧，每帧 64 个 token，共 128 个时空 token，压缩为 16 个 token。

## 3. 为什么用 3D-Resampler

### 3.1 视频 token 爆炸

视频有 T 帧，每帧又有 H×W 个 patch token。如果不压缩，帧数一多，输入 LLM 的 token 数就线性爆炸。

### 3.2 为什么需要时间位置

如果只把多帧的 patch token 混在一起，模型无法区分同一空间位置在不同时刻的变化。帧编号 embedding 让 attention 知道 token 来自第几帧。

### 3.3 为什么用可学习 query

query 可以学习跨帧跟踪和汇总信息；固定 Q 个输出 token 也与上游 LLM 的上下文预算对齐。

## 4. 核心函数

### 4.1 `sincos_2d`

提供每帧的 2D 空间位置，帮助区分 patch 的行列位置。

### 4.2 `Resampler3D`

- 可学习 query + 2D query position；
- 输入是经过空间与时间位置编码的 `T*64` tokens；
- 一层 cross-attention；
- 输出 Q 个时空摘要 token。

### 4.3 `MiniCPMV45`

- 逐帧 PatchEmbed；
- 加 spatial/temporal 位置；
- 展平时间维；
- Resampler3D → mean pooling → 分类头。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 合成视频：对每张 CIFAR 图取“原图 + 水平翻转图”作为 2 帧，标签不变。
- 模型：`MiniCPMV45(grid_size=4, d_model=64)`，26,186 参数。
- token 压缩：2 帧 × 64 patch = 128 → 16 queries。
- 训练：AdamW，lr=2e-3，batch=64，8 epochs。
- 结果：`test_acc=0.3457`，`test_loss=1.7779`，耗时 16.38s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 模型能把两帧时空 token 压成 16 个 query 并完成分类，说明时空位置和 cross-attention 路径可用。
- 34.57% 不高，因为数据只有 2048 张 CIFAR、两帧只是翻转、没有真实视频时序。
- 真实 MiniCPM-V 4.5 可以在 6 帧 448×448 上做到 64 token 的压缩率；本课为小图小预算的教学版本。

## 7. 与官方实现的差异

- 官方使用 SigLIP2 视觉编码器、3D-Resampler 和更大的 LLM；
- 官方视频帧数、分辨率和压缩率都大得多；
- 本课用两帧翻转图合成“视频”，用分类头代替生成式回答；
- 没有实现 fast/deep thinking 和 OCR 训练配方。

本地官方代码：`courses/case-library/02-vlm-families/56-minicpm-v-4.5/code/MiniCPM-V/`；项目：<https://github.com/OpenBMB/MiniCPM-V>。

## 8. 自测问题

1. 3D-Resampler 相比 2D Perceiver Resampler 多了什么？
2. 为什么需要 temporal embedding？
3. token 压缩率与信息损失怎么权衡？
4. 6 帧 × 448×448 压缩到 64 token 为什么能降低 LLM 成本？
5. 如果帧顺序被打乱，模型会看到什么变化？
6. 怎样在 5090 上公平比较 bf16 与 int4 的速度？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\56-minicpm-v-4.5\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 MiniCPM-V](../../55-minicpm-v/README.md) · [下一课 DeepSeek-VL](../../57-deepseek-vl/README.md)。
