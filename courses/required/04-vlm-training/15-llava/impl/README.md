# LLaVA 最小实现：把视觉特征投影到语言空间

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课的核心是 LLaVA 的 **线性 projector**：把图像特征投影到语言模型的 embedding 维度。

## 1. 一句话理解

LLaVA 把图像编码器输出经过一个线性层，映射成 LLM 的隐藏维度，再把视觉 token 当作前缀送入 LLM，由 LLM 生成回答。

本课为了在 CIFAR 上快速验证，把 LLM 换成 10 个可学习的输出 token embedding：

```text
图像 → ImageEncoder → LinearProjector → 视觉 token
     → 与 10 个 output embeddings 做点积 → logits
```

这保留了“视觉 → projector → 语言空间”的核心接口，但没有实现完整的 LLM。

## 2. 真实 LLaVA 的数据流

```text
image
  → CLIP ViT vision encoder
  → W (linear projector)
  → visual tokens
  → [visual tokens] + [instruction tokens]
  → Vicuna / LLM
  → generated answer
```

视觉编码器通常冻结，projector 和 LLM 在视觉指令数据上训练。LLaVA 的贡献之一是：使用 GPT-4 生成多模态指令数据，并用简单的线性投影完成视觉指令微调。

## 3. 为什么这样设计

### 3.1 为什么需要 projector

图像编码器输出的是视觉特征，LLM 接收的是语言 embedding。两者维度和语义空间不同，projector 负责把视觉特征翻译成 LLM 能读取的 token。

### 3.2 为什么 LLaVA 初代用线性层

线性层参数少、训练快，而且作者想验证：不需要复杂的 Q-Former 或 cross-attention，简单的 visual instruction tuning 就能让 LLM 理解图像。

### 3.3 为什么本课用输出 token 表代替 LLM

要在 5090 上从零跑通 VLM，完整 LLM 太重。用 10 个可学习 output embeddings 当输出词表，就可以验证 projection 是否把图像特征投到了可分类的语言空间。

## 4. 数据流与形状

| 位置 | 形状 |
|---|---|
| 输入图像 | `(B,3,32,32)` |
| ImageEncoder | `(B,128)` |
| LinearProjector | `(B,64)` |
| output embeddings | `(10,64)` |
| 点积 logits | `(B,10)` |

## 5. 核心函数：是什么 / 为什么 / 怎么做

### 5.1 `ImageEncoder`

- **是什么**：小型 CNN，输出一个全局图像向量。
- **为什么**：需要一个可训练的视觉来源来验证 projector。
- **怎么做**：三层 stride-2 卷积 + BN + ReLU + 全局平均池化。

### 5.2 `LinearProjector`

- **是什么**：`nn.Linear(128,64)`。
- **为什么**：把视觉特征投到语言 embedding 维度。
- **怎么做**：直接线性变换，不做非线性。

### 5.3 `MiniLLaVA.forward`

- **是什么**：图像 → 特征 → projector → 输出 token logits。
- **为什么**：用最简单的分类任务验证 projector 是否学到可用的语言空间。
- **怎么做**：视觉 token 与 `output_embeddings` 做矩阵乘，得到 `(B,num_classes)`。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniLLaVA(feature_dim=128, llm_dim=64)`，102,592 参数。
- 训练：AdamW，lr=2e-3，batch=64，15 epochs。
- 设备：RTX 5090，耗时 16.64s。
- 结果：最终 `test_acc=0.4414`，`test_loss=2.2189`；训练 loss 降到 0.5251，明显过拟合。
- 训练过程中最好的一次 test accuracy 是 epoch 9 的 0.4746。
- 完整输出：[results.md](results.md)。

## 7. 如何解释结果

- projector 的接口能跑通，图像特征和输出 token 空间可以联合训练。
- 2048 张图 + 102k 参数 + 15 epoch 导致训练集记忆（train loss 0.525，test loss 2.219）。
- 最终准确率 44.14%，高于 10 类随机，但距离可用 VLM 还很远。
- 真实 LLaVA 使用大规模图文指令数据、CLIP 预训练视觉编码器和大语言模型；本实验只验证 projector 这一层。

## 8. 与原论文/官方实现的差异

- 原论文：CLIP ViT-L/14 → 线性 projector → Vicuna，使用 GPT-4 生成的视觉指令数据；
- 本实现：小型 CNN → 线性 projector → 10 个输出 token embedding，用 CIFAR 分类代替指令生成；
- 没有真实的指令数据、LLM、文本 tokenizer 和生成式训练。

官方代码：<https://github.com/haotian-liu/LLaVA>；本地官方代码：`courses/required/04-vlm-training/15-llava/code/LLaVA/`。

## 9. 自测问题

1. 为什么 projector 的输入输出维度不同？
2. 线性 projector 和 MLP projector 的区别是什么？
3. LLaVA 为什么可以冻结视觉编码器？
4. 视觉 token 在 LLM 输入序列中放在什么位置？
5. 本实验的 output token embeddings 对应真实 LLM 中的什么组件？
6. 如果图像分辨率翻倍，视觉 token 数和显存会怎样变化？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\15-llava\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 BLIP-2](../../../03-vision-multimodal/13-blip-2/README.md) · [下一课 LLaVA-1.5](../../16-llava-1.5/README.md)。
