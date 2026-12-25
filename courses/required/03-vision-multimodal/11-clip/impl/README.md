# CLIP 最小实现：用一个共享空间对齐图像和文本

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课不是复刻 4 亿对图文上的 CLIP，而是实现它的核心：双塔编码、单位化、可学习温度和对称对比损失。

## 1. 一句话理解

CLIP 学一个图像-文本共享空间：匹配的图文对余弦相似度高，不匹配的图文对余弦相似度低。训练后，这个空间可以直接拿来做“零样本分类”。

## 2. 是什么

```text
图片 → ImageEncoder → image_features (B,D) → L2 归一化
文本 → TextEncoder  → text_features  (B,D) → L2 归一化
                              │
                logits = scale × image_features @ text_featuresᵀ
                              │
                 对角线是正样本，其余是负样本
                              │
          L = (CE(logits, arange(B)) + CE(logitsᵀ, arange(B))) / 2
```

这里的 `scale = exp(logit_scale)`，由模型自己学习。原始 CLIP 用 Transformer 文本编码器，本实现用字符 embedding + masked mean pool，目的是用最小代码把对比学习跑通。

## 3. 为什么这样设计

### 3.1 为什么用对比学习

图像和文本本身没有统一的“标签空间”。CLIP 不训练分类器，而是让匹配图文在向量空间靠近。这样，类别名称本身就可以变成文本查询：

```text
图片特征 · “a photo of a cat”的文本特征
图片特征 · “a photo of a dog”的文本特征
```

哪一个相似度高，就预测为哪一类。这就是 zero-shot 分类。

### 3.2 为什么图像和文本都要单位化

`F.normalize(..., dim=-1)` 把每个向量缩放成长度 1。这样点积就等于余弦相似度，取值范围固定在 `[-1,1]`，温度缩放也更稳定。

### 3.3 为什么要有可学习温度

`logit_scale` 控制 softmax 的“尖锐程度”：

- 太小：所有图文对都差不多，梯度太弱；
- 太大：softmax 饱和，正样本可能仍然分不开；
- CLIP 里温度是可学习参数（初始 0.07 对应的 log 值），让模型自己找合适尺度。

### 3.4 为什么 loss 是对称的

`image→text` 的分类：每张图片从 batch 的文本里找自己的配对；`text→image` 的分类反方向再来一次。两者相加除以 2，保证两个编码器都被双向监督。

## 4. 数据流与形状

本地实验的设定：

- 训练 batch 不是普通的随机 64 张图，而是**每个类别抽一张**；
- 之所以每类一张：10 个类别的文本如果重复出现，其他同类图片会被误当负样本；每类一张可保证对角线是一对一配对；
- batch size = 10，每步计算一个 `(10,10)` 的 similarity 矩阵。

```text
images:              (10, 3, 32, 32)
image_features:      (10, 128)      # normalize 后每行长度 1
text_ids:            (10, L)        # 10 条类名 prompt
text_features:       (10, 128)      # normalize 后每行长度 1
dot product:         (10, 10)
logits = scale * dot (10, 10)
targets:             0,1,...,9       # 对角线
```

零样本分类时，图像特征和 10 个类别文本特征做点积，得到 `(N,10)`，再 `argmax`。

## 5. 核心函数：是什么 / 为什么 / 怎么做

### 5.1 `ImageEncoder`

- **是什么**：小型 CNN 图像编码器。
- **为什么**：需要一个能输出图像向量、且能在小数据上快速训练的实现。
- **怎么做**：3×3 卷积下采样 → BatchNorm → ReLU → 三层卷积到 128 维 → 全局平均池化 → 线性映射到 `embed_dim`。

### 5.2 `TextEncoder`

- **是什么**：字符级文本编码器。
- **为什么**：原论文是 Transformer，本次用最小实现先验证对比对齐。
- **怎么做**：字符查表 → 用 `attention_mask` 做 masked mean → 两层 MLP。`padding_idx=0` 保证 padding 不产生有效 embedding。

### 5.3 `MiniCLIP.forward`

- **是什么**：计算图像-文本对称对比损失。
- **为什么**：这是 CLIP 能够把两种模态拉到一起的目标函数。
- **怎么做**：两个编码器输出单位向量 → 点积乘温度 → 两个方向的 `cross_entropy` 平均。

### 5.4 `zero_shot_accuracy`

- **是什么**：不训练分类器，直接用文本 prompt 做分类。
- **为什么**：验证模型学到的是可迁移的图文对齐，而不是一个普通分类器。
- **怎么做**：对所有测试图像算图像特征；对所有类别 prompt 算文本特征；取最大相似度类别。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test；10 个类别。
- 文本 prompt：`a photo of a {class_name}`（8 个字符级词表，加上 padding 共 21）。
- 模型：`MiniCLIP(vocab_size=21, embed_dim=128)`，145,921 参数。
- 训练：每类每步随机抽一张图，batch=10，600 steps，AdamW lr=3e-3。
- 设备：RTX 5090，耗时 2.95s。
- 结果：初始零样本 accuracy `0.0859`（接近 10% 随机基线）；训练后 `0.3613`。
- 完整输出：[results.md](results.md)。

## 7. 结果解释

- 图像编码器从零训练、文本编码器也只是字符级 MLP，但仍然学出了 36% 的零样本分类，说明“按相似度对齐图文”这条路可行。
- loss 在训练中会波动，因为每一步每个类别随机抽一张图，训练 batch 很小。
- 这次 batch=10 是为了让 10 个文本和 10 张图一一配对，不是原论文的 32K batch。
- 原论文 CLIP 的优势来自海量数据、大 batch、Transformer 文本编码器和强图像编码器；本课只验证机制。

## 8. 与原论文的差异

| 项目 | 原论文 CLIP | 本实现 |
|---|---|---|
| 图像编码器 | ResNet/ViT 大规模训练 | 小型 CNN |
| 文本编码器 | Transformer | 字符 embedding + mean pool |
| 数据 | 4 亿图文对 | CIFAR-10 类名 prompt |
| batch | 很大（如 32K） | 每类一张，共 10 |
| 目标 | 对称对比学习 | 相同思想的最小版本 |
| 评价 | 多任务零样本 | 10 类 CIFAR zero-shot |

## 9. 自测问题

1. 为什么对比学习不需要给类别训练分类头？
2. 为什么要 L2 normalize？
3. 温度 `logit_scale` 变大时会怎样？
4. 如果批里两张图都叫 cat，为什么标准对角线标签会有问题？
5. 为什么要同时算 `CE(logits, y)` 和 `CE(logits.T, y)`？
6. CLIP 和普通图像分类器在推理方式上有什么不同？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\11-clip\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Swin](../../../../case-library/01-vision-backbones/54-swin-transformer/README.md) · [下一课 BLIP](../../14-blip/README.md)。
