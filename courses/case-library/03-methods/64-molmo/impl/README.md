# Molmo 最小实现：pointing head（归一化坐标回归 / 网格分类）

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Molmo 能直接输出图像坐标。本课在 CIFAR-10 上实现一个单点 pointing head，并比较归一化坐标回归与 16×16 网格分类。

## 1. 一句话理解

pointing 不是生成一段坐标文本，而是让模型直接输出图像中的位置。本课用一个小 CNN 编码图像，再分别用回归头输出 `(x,y)∈[0,1]²`，或用网格头对 16×16 个格子分类。

## 2. 伪点目标

CIFAR-10 没有 pointing 标注。本课把每张图最亮 10% 像素的质心作为目标点，按宽高归一化到 `[0,1]`。这是图像条件的目标，但不是真实物体中心标注。

```text
target_x = mean(列坐标 of top 10% brightest pixels) / (W-1)
target_y = mean(行坐标 of top 10% brightest pixels) / (H-1)
```

## 3. 数据流

```text
图像 → ImageEncoder (小 CNN) → 64 维特征
  ├─ regression: Linear(64,2) → sigmoid → (x,y)
  └─ grid:       Linear(64,256) → 16×16 网格 logits → argmax → 格子中心坐标
```

## 4. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test；目标为上述 top-10% 亮度质心。
- 训练：8 epochs，batch=64，AdamW lr=2e-3。
- 评估：归一化坐标欧氏误差；像素误差为 `norm_error × 32`。
- 目标点统计：均值 `(0.497, 0.440)`，标准差 `(0.145, 0.220)`。

| 模式 | 网格 | 参数 | 归一化误差 | 像素误差 |
|---|---:|---:|---:|---:|
| regression | — | 56,642 | **0.1205** | **3.86** |
| grid | 16 | 73,152 | 0.2024 | 6.48 |

- 完整日志：[results.md](results.md)。

## 5. 如何解释结果

- 回归头直接优化坐标，误差更低（3.86 像素）；
- 16×16 网格意味着每个格子约 2×2 像素，输出被离散化，并且网格头参数量更大，误差反而更高；
- 本课目标不是语义物体中心，而是亮度质心；它验证的是 pointing 输出接口和坐标监督，而不是 Molmo 的真实能力。

## 6. 与官方实现的差异

- 官方 Molmo 有 7B/70B 级模型、PixMo 大规模 point/pointing 数据和完整坐标 token 生成；
- 本课把 pointing 简化成小 CNN 的回归头或网格头；
- 没有实现文本指令条件、图像坐标 token 化、多点和多模态对话；
- 没有下载巨大权重，只验证结构和监督方式。

本地官方代码：`courses/case-library/03-methods/64-molmo/code/molmo/`；项目：<https://github.com/allenai/molmo>。

## 7. 自测问题

1. Molmo 的 pointing 和 grounding 的坐标文本有什么不同？
2. 回归头和网格头各有什么优点？
3. 网格大小如何影响坐标误差？
4. 为什么 CIFAR 上的伪点目标不能代表真实 pointing 能力？
5. PixMo 这类开放数据对 pointing 训练有什么价值？
6. 为什么 pointing 可以增强 VLM 的空间理解？

## 8. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\03-methods\64-molmo\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 LLaVA-OneVision](../../../../required/04-vlm-training/19-llava-onevision/README.md) · [下一课 Florence-2](../../../../electives/01-generation/26-florence-2/README.md)。
