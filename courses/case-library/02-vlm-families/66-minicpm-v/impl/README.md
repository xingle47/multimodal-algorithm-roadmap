# MiniCPM-V 最小实现：Perceiver Resampler 与视觉 token 压缩

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> MiniCPM-V 早期版本使用 SigLIP 视觉编码器 + Perceiver Resampler，把大量视觉 token 压缩为 64 个 query token。本课用一个小 CNN 和 1 层 cross-attention 重现 resampler 接口，并比较 query 数为 4、16、64 的效果。

## 1. 一句话理解

高分辨率图像的 patch token 数可能很多，但端侧语言模型的上下文和显存有限。Perceiver Resampler 用少量可学习 query 对图像 token 做交叉注意力，把视觉信息压缩成固定数量的 token。

## 2. 数据流

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)                 (B,64,64)
  → PerceiverResampler:
      可学习 query (Q,64)
      query + 2D sincos 位置
      image tokens + 2D sincos 位置
      cross-attention                (B,Q,64)
  → mean over queries                (B,64)
  → Linear(64,10)
```

Q 由 `grid_size²` 决定：`grid_size=2 → Q=4`，`grid_size=4 → Q=16`，`grid_size=8 → Q=64`。

## 3. 为什么用 Perceiver Resampler

### 3.1 降低视觉 token 数

如果直接使用图像 token，高分辨率图像会占用大量 LLM 上下文。resampler 用固定数量的 query 表示整张图，可以大幅减少视觉 token。

### 3.2 为什么用可学习 query

query 决定“抽取哪些信息”。训练后，不同 query 会关注不同的视觉区域或语义属性。

### 3.3 为什么 query 和图像都要加 2D 位置

resampler 本身没有卷积，只是 attention。2D 正弦位置让 query 知道自己的空间位置，也让 key/value 保留图像的行列结构。官方 `omnilmm/model/resampler.py` 也使用 2D sincos 位置编码。

## 4. 核心函数

### 4.1 `PatchEmbed`

4×4 卷积把 32×32 图像变成 64 个 64 维视觉 token。

### 4.2 `sincos_2d`

用归一化行列坐标生成 2D 正弦位置编码。不同网格尺寸都可复用，不需要固定长度的位置表。

### 4.3 `PerceiverResampler`

- 可学习 query + query 位置；
- 图像 token + 图像位置；
- `ln_q`、`ln_kv`、`MultiheadAttention`；
- 输出归一化后再做线性投影。

### 4.4 `MiniCPMV`

PatchEmbed → Resampler → mean query → 分类头。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniCPMV(d_model=64, grid_size∈{2,4,8})`，每个配置 8 epochs。
- 结果：

| grid_size | query token 数 | 参数 | test_acc |
|---:|---:|---:|---:|
| 2 | 4 | 25,290 | 0.4023 |
| 4 | 16 | 26,058 | 0.3477 |
| 8 | 64 | 29,130 | 0.3379 |

- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 更多的 query 没有带来更高的准确率，反而略低。原因之一是 CIFAR 只有 2048 张图，query 越少反而形成更强的瓶颈/正则化。
- MiniCPM-V 用 64 个 query 配合大规模预训练和更高分辨率数据，目标是保留高分辨率细节和 OCR 信息；本课 toy 数据不能直接套用这个结论。
- 该实验验证了 query 数、参数量和准确率之间的权衡，也验证了 cross-attention 压缩接口。

## 7. 与官方实现的差异

- 官方使用 SigLIP-400M 视觉编码器、MiniCPM-2.4B LLM 以及完整多模态预训练；
- 官方 resampler 的 query 数固定为 64，并处理高分辨率图像；
- 本课用小型 CNN + 小 query + CIFAR 分类；
- 没有实现自适应视觉编码、视频 3D-Resampler 和端侧量化部署。

本地官方代码：`courses/case-library/02-vlm-families/66-minicpm-v/code/MiniCPM-V/`，尤其是 `omnilmm/model/resampler.py`；项目：<https://github.com/OpenBMB/MiniCPM-V>。

## 8. 自测问题

1. Perceiver Resampler 用 query 从图像取了什么？
2. query 数越多，准确率一定越高吗？为什么？
3. 2D sincos 位置编码对 resampler 有什么帮助？
4. 如果要支持高分辨率图像，visual token 数与显存如何权衡？
5. MiniCPM-V 为什么适合手机端部署？
6. 本课的 resampler 与 Qwen-VL 的 adapter、BLIP-2 的 Q-Former 有什么相似之处？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\66-minicpm-v\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 GLM-4.1V/4.5V](../../65-glm-4.1v-4.5v/README.md) · [下一课 MiniCPM-V 4.5](../../67-minicpm-v-4.5/README.md)。
