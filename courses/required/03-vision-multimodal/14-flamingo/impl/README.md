# Flamingo 最小实现：Perceiver Resampler + 门控交叉注意力

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Flamingo 的结构是：视觉编码器 → Perceiver Resampler → 在冻结 LLM 中插入门控交叉注意力。本课保留两个关键机制：**16 个视觉 token 压成 4 个 query**，以及**初始化在 0 的 gate**。

## 1. 一句话理解

门控交叉注意力的门初始化为 0，因此在训练开始时视觉通路完全关闭，模型等价于原来的语言模型；训练让 gate 逐渐打开，视觉信息才进入文本表示。

## 2. 数据流

```text
图像 (B,3,32,32)
  → PatchEmbed(8x8)                (B,16,64)
  → PerceiverResampler             (B,4,64)
文本 prompt (B,L)
  → 字符 embedding + 位置          (B,L,64)
GatedCrossAttention:
  q = text, kv = 4 个视觉 token
  out = text + tanh(gate) * attn(...)
  → mean pool over text             (B,64)
  → Linear(64,10)
```

## 3. 为什么 Flamingo 这样设计

### 3.1 为什么要冻结语言模型

Flamingo 希望把已有的 LLM 当作语言先验，只学习“如何把视觉信息注入语言模型”。冻结 LLM + 门控交叉注意力可以减少训练成本。

### 3.2 为什么 gate 初始化为 0

`tanh(0)=0`，所以初始时 `out = text`。视觉信息不会破坏预训练语言模型的原有行为。随着训练进行，gate 逐步学习到合适的值，模型逐渐打开视觉通路。

### 3.3 为什么 Perceiver Resampler 把 16 压到 4

交叉注意力需要的视觉 key/value 长度固定更省。Resampler 用 4 个 query 对图像 token 做 attention，把视觉序列压成固定长度。

## 4. 核心函数

### 4.1 `PerceiverResampler`

4 个可学习 query，对 16 个视觉 token 做一层 cross-attention，输出 `(B,4,D)`。

### 4.2 `TextEncoder`

字符 embedding + 位置 embedding，提供 prompt 表示。

### 4.3 `GatedCrossAttention`

`attn` 的 query 是文本，key/value 是 4 个视觉 token；`gate` 是 `d_model` 维参数，初始化为 0；输出加上 `tanh(gate) * attn_out`。

### 4.4 `MiniFlamingo`

视觉 token 16→4，文本经门控交叉注意力后做平均池化分类。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniFlamingo(vocab_size=..., d_model=64)`，54,410 参数。
- prompt：`what is in this image?`，字符级。
- 检查：`logits_shape=(64,10)`，`gate_grad=True`，说明 shape 和梯度都正常。
- 训练：AdamW，lr=2e-3，batch=64，12 epochs。
- 结果：`test_acc=0.2930`，`test_loss=1.9338`，`gate_abs=0.0498`，耗时 1.80s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- gate 从 0 增长到 `gate_abs≈0.0498`，说明视觉通路确实被打开了。
- 准确率 29.30% 较低，因为：视觉只经过 4 个 query、文本是固定 prompt、没有自注意力语言模型、所有组件都从零训练。
- 本实验的意义是验证 Flamingo 的 **resampler + gated cross-attention + zero-init gate** 机制，而不是复现 80B 模型的 few-shot 能力。

## 7. 与官方实现的差异

- 官方 Flamingo 冻结视觉编码器和 LLM；
- 本课所有组件从零训练，以验证门控和梯度；
- 官方有 64 个视觉 query、多个 gated xattn 层和交错图文序列；
- 本课只实现一个 resampler 和一个 gate。

本地复刻：`courses/required/03-vision-multimodal/14-flamingo/code/open_flamingo/`；官方无公开训练代码，参考项目：<https://github.com/mlfoundations/open_flamingo>。

## 8. 自测问题

1. 为什么 gate 初始化为 0 不会破坏预训练 LLM？
2. `tanh(gate)` 和直接 `gate` 有什么区别？
3. Resampler 为什么可以把 16 个 token 压到 4 个？
4. Flamingo 和 LLaVA 的视觉连接方式有什么本质区别？
5. 为什么要冻结视觉编码器和 LLM？
6. 如果把 gate 初始化为 1，会发生什么？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\14-flamingo\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Kimi-VL](../../../../case-library/02-vlm-families/60-kimi-vl/README.md) · [下一课 SigLIP](../../10-siglip/README.md)。
