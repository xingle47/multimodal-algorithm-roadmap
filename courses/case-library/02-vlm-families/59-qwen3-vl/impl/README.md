# Qwen3-VL 最小实现：DeepStack 多层视觉特征融合

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Qwen3-VL 的关键词包括 interleaved-MRoPE、DeepStack、长上下文和 thinking 模式。12 课已经实现过 M-RoPE；本课聚焦另一个核心：**DeepStack 的多层视觉特征融合**。

## 1. 一句话理解

普通 ViT 只把最后一层特征交给连接器。Qwen3-VL 的 DeepStack 把视觉编码器多个深度的特征直接接入语言模型的不同层。本课把它简化为：收集 2 层 ViT 的输出，各自投影后融合，再用融合结果分类。

## 2. 数据流

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)                  (B,64,64)
  → pos_embed
  → ViT Layer 1 → feature_1          (B,64,64)
  → ViT Layer 2 → feature_2          (B,64,64)
  → DeepStackFusion:
      proj_1(feature_1) + level_1
      proj_2(feature_2) + level_2
      → LayerNorm                     (B,64,64)
  → mean pooling                     (B,64)
  → Linear(64,10)
```

## 3. 为什么 DeepStack 要融合多层特征

- 浅层特征保留边缘、纹理、局部结构；
- 深层特征包含更强的语义信息；
- 只取最后一层可能丢失细粒度细节；
- 把不同层的特征接入模型，可以在不同抽象层级使用视觉信息。

真实 Qwen3-VL 的 DeepStack 会把 ViT 的多层特征注入 LLM 的对应层；本课在分类头之前对多层特征做一次融合，是更小的教学版本。

## 4. 核心函数：是什么 / 为什么 / 怎么做

### 4.1 `PatchEmbed`

- 4×4 卷积，把 32×32 图像变成 8×8 个 64 维 token。
- 直接 flatten 后接 `TransformerEncoderLayer`。

### 4.2 `DeepStackFusion`

- **是什么**：每个视觉深度一个线性投影和一个可学习深度向量。
- **为什么**：不同层特征维度和语义不同，需要先投影再融合。
- **怎么做**：对每层 `proj_i(feature_i) + level_embed_i` 求和，最后 LayerNorm。

### 4.3 `MiniQwen3VL`

- 2 层 `nn.TransformerEncoderLayer` 依次产生两个深度的特征；
- 所有深度特征送入 `DeepStackFusion`；
- mean pooling 后分类。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniQwen3VL(d_model=64, n_heads=4, n_layers=2)`，83,530 参数。
- 训练：AdamW，lr=2e-3，batch=64，15 epochs。
- 结果：`test_acc=0.4258`，`test_loss=1.7120`，耗时 17.81s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 42.58% 高于随机 10%，说明多层特征融合路径可用。
- 训练 loss 1.1741，测试 loss 1.7120，仍有过拟合。
- 本实验没有实现 interleaved-MRoPE、LLM 注入、256K 上下文和 thinking 模式；它只验证了 DeepStack 的“多层视觉特征进入后续模块”这一核心思想。

## 7. 与官方实现的差异

- 官方 DeepStack 向 LLM 的多个层注入视觉特征；本课在分类前融合；
- 官方使用更大的视觉编码器、LLM 和长上下文；
- 本课用 2 层、64 维的小模型和 CIFAR 分类任务，速度优先。

本地官方代码：`courses/case-library/02-vlm-families/59-qwen3-vl/code/Qwen3-VL/`；项目：<https://github.com/QwenLM/Qwen3-VL>。

## 8. 自测问题

1. DeepStack 为什么不只使用 ViT 最后一层？
2. 浅层和深层特征各自包含什么信息？
3. DeepStack 与 Q-Former 的跨层连接有什么不同？
4. interleaved-MRoPE 和 12 课的 M-RoPE 有什么关系？
5. 长上下文对多图/长文档的视觉 token 有什么影响？
6. instruct 和 thinking 模式在数据与推理上有什么差别？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\59-qwen3-vl\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Qwen2.5-VL](../../58-qwen2.5-vl/README.md) · [下一课 InternVL](../../60-internvl/README.md)。
