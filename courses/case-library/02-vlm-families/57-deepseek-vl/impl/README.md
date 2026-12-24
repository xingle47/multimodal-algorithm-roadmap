# DeepSeek-VL 最小实现：混合视觉编码器

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> DeepSeek-VL 使用混合视觉编码器来兼顾语义与细节（如 SigLIP + SAM 一类组合）。本课用“低分辨率语义分支 + 高分辨率细节分支”模拟这个思想，并比较单分支与混合分支。

## 1. 一句话理解

一个视觉编码器很难同时兼顾全局语义和局部文字/细节。混合编码器让两个分支看同一张图的不同分辨率，再把特征拼起来分类。

## 2. 数据流

```text
图像 (B,3,32,32)
  ├─→ 下采样到 16x16 → semantic ConvBranch → (B,64)
  └─→ 原始 32x32    → detail ConvBranch    → (B,64)

hybrid: concat → (B,128) → Linear(128,64) → GELU → Linear(64,10)
semantic/detail 模式：只使用其中一个分支
```

## 3. 为什么需要混合编码器

### 3.1 语义分支

低分辨率图保留了全局布局和物体类别信息，对分类和场景理解很重要。

### 3.2 细节分支

高分辨率图保留边缘、纹理、文字和局部结构，对 OCR、图表和细粒度识别很重要。

### 3.3 如何避免高分辨率 token 爆炸

本课用全局平均池化把每个分支压成一个向量，所以每张图只有 2 个视觉特征。真实 DeepSeek-VL 使用更复杂的视觉 token 压缩和动态分辨率策略；核心目标都是：保留细节，但不让视觉 token 无限制增长。

## 4. 核心函数

### 4.1 `ConvBranch`

三层卷积 + BN + ReLU + 自适应全局平均池化，输出 64 维特征。

### 4.2 `HybridVisionEncoder`

- `semantic` 分支输入 16×16；
- `detail` 分支输入 32×32；
- `hybrid` 模式 concatenate 两个特征；
- `mode` 参数支持三种配置，便于做对照。

### 4.3 `MiniDeepSeekVL`

混合视觉编码器 + 两层 MLP 分类头。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 配置：semantic、detail、hybrid 三种 mode，各 8 epochs。
- 结果：

| mode | 参数 | test_acc |
|---|---:|---:|
| semantic | 61,322 | 0.4082 |
| detail | 61,322 | 0.3691 |
| hybrid | 121,930 | **0.4453** |

- 完整输出：[results.md](results.md)。

## 6. 如何解释结果

- 在 CIFAR 小图实验中，语义分支（40.82%）强于细节分支（36.91%）。
- 混合分支达到 44.53%，说明两种分辨率的特征可以互补。
- 混合模型参数量是单分支的约 2 倍，因此收益也伴随成本上升。
- 本实验不能代表 DeepSeek-VL 在 OCR 和图表任务上的效果；那些任务需要真实高分辨率数据。

## 7. 与官方实现的差异

- 官方使用 SigLIP + SAM 等强视觉编码器；
- 官方有视觉 token 压缩、动态分辨率和 DeepSeek-VL2 的 MoE 架构；
- 本课用两个小 CNN 分支模拟“语义 + 细节”；
- 没有 OCR、网页、图表等真实世界预训练数据。

本地官方代码：`courses/case-library/02-vlm-families/57-deepseek-vl/code/DeepSeek-VL/` 和 `DeepSeek-VL2/`；项目：<https://github.com/deepseek-ai/DeepSeek-VL>。

## 8. 自测问题

1. 为什么视觉编码器要混合不同分辨率？
2. 语义特征和细节特征各适合什么任务？
3. 如何在不丢细节的情况下控制 visual token 数？
4. 混合分支为什么可能比单分支好，代价是什么？
5. DeepSeek-VL2 的 MoE 设计与视觉编码器有什么关系？
6. OCR 数据为什么比普通图像分类数据更难准备？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\57-deepseek-vl\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 MiniCPM-V 4.5](../../56-minicpm-v-4.5/README.md) · [下一课 PaliGemma](../../58-paligemma/README.md)。
