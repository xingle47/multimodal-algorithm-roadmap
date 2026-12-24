# Cambrian-1 最小实现：Spatial Vision Aggregator（SVA）

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Cambrian-1 是“视觉中心”的多模态研究，提出 Spatial Vision Aggregator 融合多尺度视觉特征。本课实现两条视觉流（细粒度 64 token、粗粒度 16 token）+ 8 个可学习 query + 2D 空间位置编码。

## 1. 一句话理解

不同视觉 backbone/分辨率提供互补信息。SVA 先把多尺度特征加上空间位置和层级 embedding，再用 learnable query 对融合后的 80 个 token 做 spatial cross-attention，输出固定 8 个视觉 token。

## 2. 数据流

```text
图像 (B,3,32,32)
  ├─→ PatchEncoder(patch=4) → 8x8=64 tokens → + 2D pos + level 0
  └─→ PatchEncoder(patch=8) → 4x4=16 tokens → + 2D pos + level 1
拼接 → 80 tokens
8 个可学习 query → cross-attention → 8 个视觉摘要
→ mean → Linear(64,10)
```

## 3. 为什么用 SVA

- 细粒度流保留局部细节，粗粒度流覆盖大范围语义；
- 不同分辨率的 token 不在同一空间网格上，直接 concat 后无法区分位置；
- 2D sincos 位置编码和 level embedding 让 token 保留尺度/位置身份；
- learnable query 把任意数量的多尺度 token 压到固定数量，便于接后续模块。

## 4. 核心函数

### 4.1 `PatchEncoder`

`Conv2d(kernel=patch, stride=patch)` 产生 patch token；patch=4 得 64 token，patch=8 得 16 token。

### 4.2 `SpatialVisionAggregator`

- 8 个可学习 query，query 用 4×2 的 2D sincos 位置；
- `cross_attn` 的 K/V 是 80 个多尺度 token；
- FFN 残差后输出 8 个视觉 token。

### 4.3 `MiniCambrian`

两条 PatchEncoder 流 → 融合 SVA → 平均 query → 分类。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniCambrian(d_model=64, n_heads=4)`，50,506 参数。
- 形状：fine 64、coarse 16、fused 80、output query 8。
- 训练：AdamW，lr=2e-3，batch=64，8 epochs。
- 结果：`test_acc=0.3887`，`test_loss=1.7086`，耗时 13.29s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 38.87% 高于随机 10%，说明多尺度 token 经 SVA 能够完成分类。
- 输出 token 只有 8 个，验证了“多尺度输入 → 固定 query 数”的接口。
- 没有实现 Cambrian-1 的多个真实视觉 encoder、CV-Bench 和完整多模态数据；本课的目标是 SVA 数据流。

## 7. 与官方实现的差异

- 官方有多视觉 backbone、更大分辨率、更多 query、真实大规模训练；
- 本课用两条小 patch encoder 模拟多尺度；
- SVA 简化为一层 cross-attention，没有完整的 deformable attention；
- 用分类代替生成式 MLLM。

本地官方代码：`courses/case-library/03-methods/63-cambrian-1/code/cambrian/`；项目：<https://github.com/cambrian-mllm/cambrian>。

## 8. 自测问题

1. 为什么不同尺度的视觉 token 需要空间位置编码？
2. level embedding 的作用是什么？
3. SVA 为什么用 learnable query？
4. 多尺度特征相比单尺度特征的优势是什么？
5. 80 个 token 压到 8 个会不会丢失信息？如何权衡？
6. CV-Bench 这类视觉中心评测为什么重要？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\03-methods\63-cambrian-1\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 What Matters When Building VLMs](../../../../required/04-vlm-training/18-what-matters-vlm/README.md) · [下一课 LLaVA-OneVision](../../../../required/04-vlm-training/19-llava-onevision/README.md)。
