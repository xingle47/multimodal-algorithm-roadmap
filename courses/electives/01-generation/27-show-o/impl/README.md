# Show-o 最小实现：自回归文本头 + 图像掩码扩散头

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Show-o 用一个 Transformer 统一多模态理解和生成：文本用自回归，图像用离散扩散/掩码建模。本课实现共享 token/位置空间的双头 Transformer，并在 CIFAR-10 上联合训练文本 token loss 和图像 token loss。

## 1. 一句话理解

理解分支用“看图像 + 文本前缀，下一 token 自回归预测”训练；生成分支用“文本条件 + 随机 mask 的图像 token，重构被 mask token”训练。两者共享同一套 Transformer 参数，但用不同的输入序列和损失。

## 2. 数据流

### 文本 token

- 每个类名转成字符 token（23 个文本词表内）；
- 输入 `[BOS, 字符…, PAD…]`，目标 `[字符…, EOS, PAD…]`。

### 图像 token

- CIFAR 图按 4×4 patch 切分，共 64 个 patch；
- 每个 patch 的平均 RGB 每通道量化为 2 bit，组合成 64 种颜色 token；
- patch 颜色 token 共享总词表，id 从 `text_vocab_size` 之后开始。

### 两条分支

```text
理解：input  = [全部图像 token] + [文本 token]
      output = text_head → 预测下一个文本 token

生成：input  = [文本条件 token] + [随机 mask 的图像 token]
      output = image_head → 重构被 mask 的图像颜色 token
```

## 3. 共享空间与注意力

- `token_embedding`：文本 token 和 64 种图像 token 共用一个词表 embedding；
- `type_embedding`：文本/图像类型 embedding；
- `pos_embedding`：共享位置 embedding；
- 自定义 omni-attention mask：
  - 文本 query：看所有图像 token + 之前文本 token（文本因果）；
  - 图像 query：看所有图像 token + 出现在它之前的文本 token（图像双向）。

## 4. 核心函数

### 4.1 `OmniBlock`

带自定义 3D 多头注意力 mask 的 Transformer block，包含注意力和 FFN 残差。

### 4.2 `ShowODualHead`

共享 token/type/position embedding，输出 `text_head` 和 `image_head`。

### 4.3 `_attn_mask`

根据文本/图像 query、文本/图像 key 和位置构造 bool mask；PAD 不可作为 key。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`ShowODualHead(text_vocab=23, image_vocab=64, d_model=64, n_heads=4, n_layers=2, max_len=80)`，83,543 参数。
- 训练：8 epochs，batch=64，AdamW lr=2e-3；每个 batch 先算 text loss 再做 50% 图像 mask 算 image loss，`loss = text_loss + image_loss`。
- 第一 step 的共享 embedding 梯度检查：`text_grad_norm=0.048573`、`image_grad_norm=0.097888`，两条损失都对共享参数产生了梯度。
- 最终：`text_acc=0.8714`（非 PAD 文本 token 准确率）、`image_acc=0.4806`（masked 图像 token 准确率）。

| 指标 | 结果 |
|---|---:|
| text token accuracy | 0.8714 |
| image masked token accuracy | 0.4806 |

- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 两条损失都成功反传到共享 `token_embedding`，说明自回归头和掩码重构头可以同时训练；
- 图像 token 只来自 4×4 patch 的平均 RGB，信息损失大，所以 image token 重构上限有限；
- text acc 是字符级 token 准确率，不等于整句完全正确；
- `image_acc` 是在固定 checkerboard mask 上的 masked token 类别准确率，不是 FID 等生成指标。

## 7. 与官方实现的差异

- 官方 Show-o 使用大规模 VQ tokenizer、预训练 Transformer 和真实图像生成训练；
- 本课用 RGB 颜色量化代替 VQ codebook，用 2 层小 Transformer 和 CIFAR 小数据；
- 没有实现离散扩散采样调度、CFG、生成质量评测和 Show-o2 版本；
- 注意力掩码和双头对应的是最小原理验证，不是完整训练配方。

本地官方代码：`courses/electives/01-generation/27-show-o/code/Show-o/`；项目：<https://github.com/showlab/Show-o>。

## 8. 自测问题

1. Show-o 为什么对文本用自回归、对图像用离散扩散？
2. 图像 query 和文本 query 的注意力掩码有什么不同？
3. 图像 token 和文本 token 如何共享词表和位置空间？
4. 为什么图像重构 loss 能反传到共享 token embedding？
5. 本课 `image_acc` 为什么不能代表生成质量？
6. 若换成真实 VQ tokenizer，训练和推理成本会怎样变化？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\01-generation\27-show-o\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Florence-2](../../26-florence-2/README.md) · [下一课 Janus](../../28-janus/README.md)。
