# SigLIP 最小实现：sigmoid pairwise loss 对比 softmax 对比损失

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> SigLIP 把 CLIP 的 softmax/InfoNCE 改为逐对 sigmoid loss。本课用同一套双塔编码器、同一批 CIFAR-10 图文数据对比两种损失，并测试 batch=4 与 batch=10。

## 1. 一句话理解

CLIP 在一个 batch 内做 softmax，每个图文对要和所有其他文本/图像竞争；SigLIP 对每一对图文独立做二分类：对角线是正样本，其他位置是负样本。

## 2. 两种损失

```text
图像 (B,3,32,32) → ImageEncoder → image_emb (B,64) → L2 normalize
文本 token → TextEncoder → text_emb (B,L,64) → L2 normalize
image_emb @ text_emb.T → similarity (B,B) → SigmoidLoss / SoftmaxLoss
```

**CLIP softmax（InfoNCE）**：

```text
logits = scale * similarity
loss = 0.5 * (CE(logits, diagonal) + CE(logits.T, diagonal))
```

**SigLIP sigmoid**：

```text
logits = scale * similarity + bias
labels = 2*I - 1
loss = -mean(logsigmoid(labels * logits))
```

SigLIP 的 bias 可学习，允许模型调整“正样本”和“负样本”的总体偏向；它的 loss 不需要对整行做 softmax。

## 3. 实验设计

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 文本：10 个 `a photo of a {class}` prompt，字符级编码。
- 模型：`MiniCLIP(vocab_size, d_model=64)`，图像和文本编码器共享给两种损失。
- 训练：500 steps；每步从当前 batch 的类别中每类抽 1 张图（batch=4 或 10）。
- 评估：
  - i2t：每张测试图在 10 个文本 prompt 中检索正确类别的 R@1；
  - t2i：每个文本 prompt 在 512 张测试图检索，检查最近图的类别是否匹配。

## 4. 结果

| loss | batch | i2t R@1 | t2i R@1 | final loss |
|---|---:|---:|---:|---:|
| sigmoid | 4 | 0.2910 | 0.4000 | 0.4901 |
| sigmoid | 10 | 0.3516 | 0.4000 | 0.2566 |
| softmax | 4 | 0.2266 | 0.4000 | 1.1475 |
| softmax | 10 | 0.3633 | 0.7000 | 1.6815 |

- 初始 i2t 均为 0.0957，接近 10 类随机。
- batch=4 时 sigmoid 的 i2t 高于 softmax（0.2910 vs 0.2266）；batch=10 时 softmax 略高（0.3633 vs 0.3516）。
- 样本很小（10 类、小网络、500 steps），结果不足以复现 SigLIP 论文的大规模结论；但能看到损失形式和 batch 大小的交互影响。

## 5. 核心函数

### 5.1 `MiniCLIP`

图像 CNN 和文本字符编码器都做 L2 归一化，输出同一 64 维空间中的向量。

### 5.2 `SigmoidLoss`

`logit_scale` 和 `logit_bias` 都是可学习参数；构造 ±1 标签矩阵后逐元素计算 log-sigmoid。

### 5.3 `SoftmaxLoss`

对称计算图像→文本和文本→图像两个方向的交叉熵。

## 6. 为什么 bias 很重要

如果没有 bias，初始相似度较小，绝大多数对都是负样本，loss 可能很快把全部对推向负。bias 允许模型学习一个偏向项，让正负样本的决策边界可以平移。

## 7. 与官方实现的差异

- 官方 SigLIP 使用大规模 ViT 和更大 batch；本课使用小 CNN + 字符级文本编码器；
- 官方 JAX/Flax big_vision 实现；本地 PyTorch 参考 OpenCLIP；
- 官方结论需要更大数据和训练预算才能验证；
- 本课只做 CIFAR 小规模对照实验。

## 8. 自测问题

1. SigLIP 的 loss 和 InfoNCE 的归一化范围有什么不同？
2. 为什么 sigmoid loss 可以对整个 batch 的每一对独立计算？
3. logit scale 和 logit bias 各自起什么作用？
4. 什么情况下 CLIP softmax 仍然优于 sigmoid loss？
5. 为什么小 batch 时 softmax 的负样本数量不够？
6. 如果把文本编码器改成 Transformer，会有什么影响？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\12-siglip\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Flamingo](../../16-flamingo/README.md) · [下一课 ImageBind](../../../../case-library/03-methods/72-imagebind/README.md)。
