# LLaVA-OneVision 最小实现：AnyRes 切分与 token 形状

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现 LLaVA-OneVision 的 AnyRes 核心数据流：按长宽比选择网格，把图像切成多个子图，再拼接全局缩略图，检查视觉 token 数和 projector 输入 shape。

## 1. 一句话理解

AnyRes 不是把整张图直接压成一个向量，而是把高分辨率图像切成网格子图，同时保留一张全局缩略图；每个子图与缩略图分别编码，最后拼接成一条视觉 token 序列。

## 2. 数据流

```text
图像 (B,3,32,32)
  → AnyResTiler
       choose_grid(height,width)
       split into rows × cols tiles
       + global thumbnail
  → crops (B, num_tiles+1, 3, h, w)
  → PatchEmbed (共享)
  → projector
  → [CLS] + visual tokens
  → Transformer × 2
  → [CLS] head
```

本课 CIFAR 图是 32×32 方形图，候选网格为 `(1,1),(1,2),(2,1),(2,2)`；自动选择规则优先匹配长宽比，再在比例相同的候选中选择 tile 更多的网格，因此方形图选择 `(2,2)`。

## 3. 核心函数

### 3.1 `AnyResTiler`

- 按长宽比从候选中选择行、列数；
- `torch.chunk` 把图像切成子图；
- 生成全局缩略图并拼在子图之后；
- 返回 `(crops, grid)`。

### 3.2 `PatchEmbed`

所有子图和缩略图共享同一个 4×4 卷积 patch encoder，因此不会为每个 tile 单独造编码器。

### 3.3 `MiniLLaVAOneVision`

- tile 与 thumbnail 编码后拼接成视觉 token；
- 通过 `projector` 投到语言维度；
- 加 `[CLS]`，经过两层 Transformer，再分类。

## 4. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniLLaVAOneVision(d_model=64, n_heads=4)`，95,626 参数。
- 训练：8 epochs，batch=64，AdamW lr=2e-3。
- 自动网格：`(2,2)`，共 5 个 crop（4 个 tile + 1 个 thumbnail）。

### 候选网格 token 数

| 网格 | crop 数（含缩略图） | visual token 数 |
|---|---:|---:|
| (1,1) | 2 | 128 |
| (1,2) | 3 | 96 |
| (2,1) | 3 | 96 |
| (2,2) | 5 | 80 |

实际自动选择的 `(2,2)` 得到 `projector_input=(2, 80, 64)`（B=2 的检查 batch），最终 `test_acc=0.3496`。

## 5. 为什么 tile + thumbnail

- 子图保留局部高分辨率细节；
- 缩略图提供全局上下文，避免只看局部；
- token 序列可以同时包含局部和全局信息，便于接语言模型。

## 6. 关于 token 数的说明

本课为了在 32×32 图上做小实验，使用 patch=4，并且缩略图会被缩放到当前 tile 的大小；因此 tile 越小、每个 crop 的 token 越少，网格从 (1,1) 到 (2,2) 时总 token 数从 128 降到 80。真实 LLaVA-OneVision 会把子图编码到固定的高分辨率尺度，通常 tile 越多 token 越多。

## 7. 与官方实现的差异

- 官方使用大量高分辨率图像、视觉 encoder 固定分辨率、LLM 和生成式训练；
- 本课用 CIFAR-10 小图和两层小 Transformer 验证 AnyRes 数据流；
- 没有实现多图/视频任务迁移和 0.5B/7B 权重推理；
- 没有实现 T5/Qwen 语言模型。

本地官方代码：`courses/required/04-vlm-training/21-llava-onevision/code/LLaVA-NeXT/`；项目：<https://github.com/LLaVA-VL/LLaVA-NeXT>。

## 8. 自测问题

1. AnyRes 为什么同时需要子图和缩略图？
2. 如何为不同的长宽比选择 grid？
3. 网格变多时，token 数一定增加吗？本课为什么不是？
4. 真实 LLaVA-OneVision 的视觉 token 预算受哪些因素影响？
5. 同一个模型如何服务单图、多图和视频？
6. 为什么高分辨率对 OCR 和文档理解重要？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\21-llava-onevision\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Cambrian-1](../../../../case-library/03-methods/74-cambrian-1/README.md) · [下一课 Molmo & PixMo](../../../../case-library/03-methods/75-molmo/README.md)。
