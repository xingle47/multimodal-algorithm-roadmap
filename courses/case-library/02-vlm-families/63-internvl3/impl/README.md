# InternVL3 最小实现：V2PE 多分辨率位置编码

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 官方 README 把 InternVL3 的关键设计列为 V2PE、Native Multimodal Pre-Training、Mixed Preference Optimization 和 Multimodal Test-Time Scaling。本课实现其中的 **V2PE（Variable Visual Position Encoding）** 思路。

## 1. 一句话理解

不同分辨率图像会产生数量不同的 patch token。固定长度的可学习位置表很难同时适配 4×4 和 8×8 网格。本课用归一化的连续二维位置编码，让同一套模型参数处理多种分辨率；并加一个可学习的 `pos_scale` 让位置间隔可调。

## 2. 数据流

```text
32x32 图像 → PatchEmbed(4x4) → 8x8=64 tokens
16x16 图像 → PatchEmbed(4x4) → 4x4=16 tokens

两者都进入同一个 MiniInternVL3：
  tokens + Variable2DPosition(H,W) → TransformerEncoderLayer × 2
  → mean pooling → Linear(64,10)
```

## 3. 为什么需要 V2PE

### 3.1 固定位置表的问题

`nn.Embedding(64, D)` 只能编码 64 个位置。如果模型要处理不同分辨率，token 数会变化；位表大小和 token 数一绑定，模型就不灵活。

### 3.2 归一化连续坐标

本课把行、列坐标归一化到 `[0,1]`：

- 8×8 网格的行坐标是 `0, 1/7, ..., 1`；
- 4×4 网格的行坐标是 `0, 1/3, ..., 1`。

不同分辨率都有相同的坐标范围，但实际间隔由分辨率决定，这就是“variable interval”的直观含义。

### 3.3 为什么用正弦编码

正弦编码没有固定长度，可以任意生成位置；`pos_scale` 进一步让模型学习位置间隔的缩放。

## 4. 核心函数

### 4.1 `Variable2DPosition`

- **是什么**：归一化连续 2D 正弦位置编码。
- **为什么**：支持任意 H×W 的 patch 网格。
- **怎么做**：行/列分别生成 sin/cos，各占一半维度；加可学习尺度 `pos_scale`。

### 4.2 `MiniInternVL3`

- **是什么**：PatchEmbed + V2PE + 2 层 TransformerEncoderLayer + 分类头。
- **为什么**：验证同一个模型能在 32×32 和 16×16 输入上训练与评估。
- **怎么做**：前向时从图像尺寸计算网格大小，再生成对应位置编码。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 两种训练分辨率：32×32（64 token）和 16×16（16 token）。
- 模型：`MiniInternVL3(d_model=64, n_heads=4, n_layers=2)`，70,859 参数。
- 训练：每个 epoch 分别跑 32 和 16 两个 loader，10 epochs。
- 结果：
  - 32×32：`acc32=0.4004`；
  - 16×16：`acc16=0.3828`；
  - 耗时 18.44s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 同一个模型能完成两个分辨率的前向和反向，说明位置编码不依赖固定 token 数。
- 32×32 比 16×16 准确率高约 1.8 个百分点，符合“分辨率更高、信息更多”的直觉。
- V2PE 本身不能替代数据与预训练；这里的精度只是小数据集上的可行性验证。

## 7. 与官方实现的差异

- 官方 V2PE 在 LLM 的位置编码层使用可变位置间隔；
- 本课在视觉编码器入口使用归一化 2D 正弦编码，是一个简化的 V2PE 类比；
- 没有实现 Native Multimodal Pre-Training、MPO 和 Test-Time Scaling；
- 真实 InternVL3 使用更大视觉编码器、LLM 和多阶段数据。

本地官方代码：`courses/case-library/02-vlm-families/63-internvl3/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 8. 自测问题

1. 为什么固定长度位置表不适合多分辨率？
2. 归一化坐标如何改变位置间隔？
3. 正弦位置编码为什么可以处理任意长度？
4. V2PE 在 LLM 侧和视觉侧可能有什么区别？
5. 如果输入 64×64，模型会生成多少个 token？
6. Native Multimodal Pre-Training 与后训练阶段再接视觉有什么不同？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\63-internvl3\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 InternVL 2.5](../../62-internvl-2.5/README.md) · [下一课 InternVL 3.5](../../64-internvl-3.5/README.md)。
