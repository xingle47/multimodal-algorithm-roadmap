# What Matters When Building VLMs 最小实现：cross-attention vs token-concatenation

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 这篇 Idefics2 配方论文比较了视觉-语言融合方式、冻结策略、分辨率和数据配方。本课用同一套 CIFAR 小模型实现 cross-attention 和 token-concatenation 两种融合，并测试视觉编码器冻结/解冻。

## 1. 一句话理解

cross-attention 让文本 token 作为 query 读取图像 token；token-concatenation 把图像和文本 token 拼成一条序列，让它们一起做 self-attention。

## 2. 两种融合方式

### 2.1 cross-attention

```text
图像 → 64 visual tokens
文本 → L text tokens
text_tokens + CrossAttn(Q=text, K/V=image) + FFN
→ 文本部分 masked mean → head
```

### 2.2 token-concatenation

```text
[visual_1..visual_64, text_1..text_L]
  → TransformerEncoderLayer（图像和文本互相看）
  → 文本部分 masked mean → head
```

Idefics2 论文中的全自回归式方案更接近 token-concatenation；本课用 `[CLS]+visual+prompt` 的分层结构及其简化版。

## 3. 为什么要比较冻结/解冻

- 冻结视觉编码器：保留已有视觉先验，训练更快、更省显存；
- 解冻视觉编码器：允许视觉特征适配下游任务，但更容易在小数据上过拟合。

本课的视觉 patch 投影是从零训练的，所以冻结的意义与预训练 ViT 不完全相同；它更像是一个从零训练时的正则化策略。

## 4. 核心函数

### 4.1 `MiniIdefics2`

图像 patch embedding + 字符文本 embedding + 文本位置。

### 4.2 cross 路径

`cross_attn` 的 Q 是文本、K/V 是图像 token；文本先经过 LayerNorm；之后加 FFN 残差。

### 4.3 concat 路径

`nn.TransformerEncoderLayer` 直接处理图像和文本拼成的序列；用 `src_key_padding_mask` 屏蔽文本 padding。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- prompt：`what is in this image?`（字符级）。
- 训练：每种配置 8 epochs，batch=64，AdamW lr=2e-3。
- 配置：fusion ∈ {cross, concat} × freeze_vision ∈ {True, False}。

| fusion | freeze vision | 总参数 | 可训练参数 | test_acc |
|---|---:|---:|---:|---:|
| cross | True | 40,394 | 37,258 | **0.3203** |
| cross | False | 40,394 | 40,394 | 0.2949 |
| concat | True | 40,266 | 37,130 | 0.3066 |
| concat | False | 40,266 | 40,266 | 0.3027 |

- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 在本小模型和固定 8 epoch 预算下，cross-attention 略好于 concat；
- 两种融合都从冻结视觉编码器中受益；
- 这与 Idefics2 论文中“全自回归 + LoRA 可能优于交叉注意力”的结论方向不完全一致，因为：
  - 本课没有 LoRA；
  - 视觉编码器从零训练，没有大规模预训练；
  - CIFAR 只有 2048 张；
  - token 数和模型规模都非常小。
- 这说明论文结论不能直接迁移到任意规模；要重新验证。

## 7. 与官方实现的差异

- 官方 Idefics2 使用预训练视觉 backbone、8B LLM、LoRA 和大规模多模态数据；
- 本课只实现融合方式的简化对照，没有图像分辨率实验和真实 LLM；
- 训练数据和时间预算远小于原论文。

本地代码：`courses/required/04-vlm-training/20-what-matters-vlm/code/transformers-idefics2/`；文档：<https://huggingface.co/docs/transformers/en/model_doc/idefics2>。

## 8. 自测问题

1. cross-attention 的 Q/K/V 分别来自哪里？
2. token-concatenation 为什么需要 modality 信息或位置编码？
3. 冻结视觉编码器在预训练模型和从零模型上分别有什么意义？
4. 为什么数据量越大、解冻视觉编码器越可能受益？
5. Idefics2 论文为什么强调数据质量和配比？
6. 本课为什么不能直接复现“全自回归优于 cross-attn”的结论？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\20-what-matters-vlm\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Prismatic VLMs](../../19-prismatic-vlms/README.md) · [下一课 Cambrian-1](../../../../case-library/03-methods/74-cambrian-1/README.md)。
