# VLM 入门综述：一个早期融合迷你模型

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 综述没有单一“官方核心网络”。本课把综述里的常见融合方式综合成一个**早期融合**教学模型，用来验证“视觉 token 和文本 token 进入同一个 Transformer”这条路线。
> 本课没有专属官方源码和权重（资产栏为空是预期行为）。

## 1. 一句话理解

多模态模型要回答两件事：视觉信息怎么进入语言模型，以及图像和文本在哪一步交换信息。早期融合的做法是：图像 patch 和文本 token 都先变成 token，拼成一条序列，再一起做自注意力。

## 2. 综述里常见的几类路线

| 路线 | 代表 | 思想 |
|---|---|---|
| Contrastive | CLIP | 图像编码器和文本编码器各自独立，最后用对比损失对齐 |
| Cross-attention | BLIP | 文本 token 通过交叉注意力查看图像 token |
| Projector + LLM | LLaVA | 视觉特征经 projector 变成 LLM 前缀 token |
| Early fusion | 本课教学模型 | 图像和文本 token 拼成一条序列后一起做 Transformer |

这些路线不是互斥的；很多现代 VLM 会组合多种结构。

## 3. 本课模型是什么

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)             (B,64,64)
  → 加图像 modality embedding    (B,64,64)
文本 prompt (B,L)
  → 字符 embedding              (B,L,64)
  → 加文本 modality embedding    (B,L,64)
  → 拼接 [CLS] + 图像 token + 文本 token
  → 加位置编码
  → TransformerEncoderLayer
  → 取 [CLS] → Linear(64,10)
```

text prompt 固定为 `"what is in this image?"`，所以它主要让模型练习“图文 token 共同编码”的接口，而不是实现真正的指令跟随。

## 4. 核心函数：是什么 / 为什么 / 怎么做

### 4.1 `PatchEmbed`

- **是什么**：4×4 非重叠卷积。
- **为什么**：把 32×32 图像转成 64 个 token，便于和文本 token 拼接。
- **怎么做**：`Conv2d(3,64,kernel=4,stride=4)`，`flatten(2).transpose(1,2)`。

### 4.2 模态类型 embedding

- **是什么**：`image_type` 和 `text_type` 两个可学习向量。
- **为什么**：Transformer 需要知道每个 token 来自图像还是文本。
- **怎么做**：分别加在图像 token 和文本 token 上。

### 4.3 `nn.TransformerEncoderLayer`

- **是什么**：标准自注意力 + FFN 层。
- **为什么**：让图像 token 和文本 token 在同一个序列里交换信息。
- **怎么做**：`batch_first=True`，`norm_first=True`，用 padding mask 屏蔽文本 padding。

### 4.4 分类头

- **是什么**：取 `[CLS]` 位置做 10 类分类。
- **为什么**：用 CIFAR 分类验证联合编码的接口。
- **怎么做**：`sequence[:,0] → LayerNorm → Linear → logits`。

## 5. 为什么这能代表综述

综述强调 VLM 的结构由几个关键模块组成：视觉 encoder、连接器/融合层、语言模型和训练目标。本课把视觉与文本 token 放在同一个 Transformer 里，展示“融合发生在 encoder 内部”这一设计维度；它与 CLIP 的双塔独立编码、LLaVA 的 projector+LLM 形成对照。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`EarlyFusionVLM(d_model=64, n_heads=4, num_classes=10)`，44,618 参数。
- 文本：字符级 prompt `"what is in this image?"`，vocab 13。
- 训练：AdamW，lr=2e-3，batch=64，15 epochs。
- 结果：`test_acc=0.3672`，`test_loss=1.6832`，耗时 17.28s。
- 完整输出：[results.md](results.md)。

## 7. 如何解释结果

- 36.72% 高于随机 10%，说明图像 token 和联合 Transformer 能完成分类。
- 低于 ResNet/Swin 并不意外：Transformer 从零训练、只有一个 encoder layer、文本 prompt 恒定，早期融合没有预训练先验。
- 本实验的价值是验证“图像 token 和文本 token 的共同序列”这条数据流，而不是刷 CIFAR 精度。

## 8. 与原论文/官方实现的差异

- 综述没有单一模型；本实现不是对某篇论文代码的复刻；
- 没有真实文本指令数据，也没有生成式语言模型；
- 文本 prompt 对所有图像相同，模型主要学习视觉分类；
- 课程资产清单中 10 号课程没有代码和权重，是预期行为。

## 9. 自测问题

1. 早期融合和晚期融合的区别是什么？
2. 为什么需要 modality type embedding？
3. 为什么 CLIP 不需要 cross-attention，而 BLIP 需要？
4. LLaVA 的 projector 和本课的早期融合有什么区别？
5. 如果文本 prompt 对所有图像都一样，模型还能从哪些地方学习？
6. 如果要让这个模型做生成，需要改动哪些地方？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\55-vlm-survey\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 LLaVA-1.5](../../../../required/04-vlm-training/18-llava-1.5/README.md) · [下一课 Qwen-VL](../../56-qwen-vl/README.md)。
