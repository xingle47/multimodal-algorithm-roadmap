# Qwen-VL 最小实现：位置感知的视觉适配器

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现 Qwen-VL 的 **position-aware vision-language adapter**：给图像 patch token 加 2D 位置编码，再用可学习 query 做交叉注意力，压成固定数量的视觉 token。

## 1. 一句话理解

Qwen-VL 先用 ViT 把图像编码成 patch token，再通过位置感知的适配器把视觉信息压成一组可供 LLM 使用的 token。位置编码让 adapter 知道每个 patch 在图像中的行列位置；可学习 query 决定“要抽取哪些视觉信息”。

本课把 ViT 换成小 CNN/patch 投影，把 LLM 换成分类头，重点验证这条适配器数据流。

## 2. 数据流

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)                 (B,64,64)
  → 加 2D 正弦位置编码                (B,64,64)
  → PositionAwareAdapter:
      8 个可学习 queries (B,8,64)
      queries 对图像 tokens 做 cross-attention
      → (B,8,64)
  → mean over 8 queries              (B,64)
  → LayerNorm → Linear(64,10)
```

## 3. 为什么这样设计

### 3.1 为什么需要 2D 位置编码

图像 token 被展平成序列后，如果没有位置编码，模型不知道上下左右关系。Qwen-VL 的 adapter 是“位置感知”的，因此先把行列位置注入 patch token。

### 3.2 为什么用可学习 query

query 是可训练的参数，负责向 LLM 提供固定数量的视觉 token。它们在训练中逐渐学会关注图像里有用的区域。

### 3.3 为什么用交叉注意力

自注意力只能在 query 内部交换信息；要让 query 从图像取内容，就需要 query 作为 Q、图像 token 作为 K/V。

### 3.4 为什么需要 2D 正弦位置编码而不是简单索引

- 简单索引会把二维网格压成一维顺序；
- 2D 编码保留行/列两个轴，更接近视觉空间结构；
- 正弦编码不需要学习参数。

## 4. 核心函数

### 4.1 `build_2d_sinusoidal`

生成 `(N,D)` 的位置编码：一半维度编码行坐标，一半编码列坐标；使用不同频率的 sin/cos。

### 4.2 `PositionAwareAdapter`

- `query_tokens`: `(1,Q,D)` 可学习查询；
- `q_norm`, `kv_norm`: 交叉注意力前归一化；
- `cross_attn`: query → image token；
- `mlp`: 残差前馈网络。

### 4.3 `MiniQwenVL`

- `PatchEmbed` → 64 个图像 token；
- 加位置编码；
- `PositionAwareAdapter` → 8 个视觉摘要 token；
- 平均后分类。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniQwenVL(d_model=64, n_heads=4, num_queries=8)`，38,026 参数。
- 训练：AdamW，lr=2e-3，batch=64，15 epochs。
- 结果：`test_acc=0.4004`，`test_loss=1.6817`，耗时 16.68s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 40.04% 高于随机 10%，说明带 2D 位置的视觉 token + 查询交叉注意力能完成分类。
- 模型只有 38k 参数，且从零训练，结果不高是预期；
- 真实 Qwen-VL 的优势来自 ViT 预训练、LLM、图像分辨率和多任务训练，而不是这个 toy adapter 本身。

## 7. 与官方实现的差异

- 官方 Qwen-VL 使用 ViT、更多视觉 token 和更大的 LLM；
- 官方 adapter 的 query 数远大于 8，且训练时通常会冻结视觉编码器；
- 本实验所有组件一起从零训练，并用分类头代替 LLM；
- 没有实现 Qwen-VL 的 grounding、文本检测和对话生成。

本地官方代码：`courses/case-library/02-vlm-families/45-qwen-vl/code/Qwen-VL/`；项目：<https://github.com/QwenLM/Qwen-VL>。

## 8. 自测问题

1. 为什么视觉 token 需要 2D 位置编码？
2. 可学习 query 的作用是什么？
3. 如果把位置编码去掉，图像 patch 的顺序信息会怎样丢失？
4. Qwen-VL 的 adapter 和 BLIP-2 的 Q-Former 有什么相似与不同？
5. 为什么固定数量的视觉 token 对大语言模型有帮助？
6. 若把 query 数从 8 增加到 256，会带来什么变化？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\45-qwen-vl\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 VLM 入门综述](../../44-vlm-survey/README.md) · [下一课 Qwen2-VL](../../46-qwen2-vl/README.md)。
