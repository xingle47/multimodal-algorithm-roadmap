# InternVL 1.5 最小实现：动态 tile + thumbnail + token 压缩

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现 InternVL 1.5 最关键的两个视觉侧设计：**动态高分辨率分块**和**压缩视觉 token 的 pixel shuffle 思路**。

## 1. 一句话理解

高分辨率图像如果直接编码，视觉 token 会很多。InternVL 1.5 把图像切成多个 tile，再附上一张缩略图，并用 pixel shuffle / pixel unshuffle 类操作把相邻特征折叠，减少 token 数。

## 2. 数据流

```text
图像 (B,3,32,32)
  → DynamicTiler:
      2x2 个 16x16 tile
      + 1 张 16x16 thumbnail
      → (5B,3,16,16)
  → TileEncoder:
      Conv stride2 × 2          (5B,32,4,4)
      PixelUnshuffle(2)         (5B,128,2,2)   # token 数 16 → 4，减少 4 倍
      mean over spatial         (5B,128)
      Linear(128,64)            (5B,64)
  → 每张图对 5 个 crop 特征求平均 → (B,64)
  → Linear(64,10)
```

## 3. 为什么这样做

### 3.1 为什么切 tile

如果把整张高分辨率图直接送进视觉编码器，特征图会很大，token 数量呈平方增长。切 tile 后，每个视觉编码器只处理固定大小的小图，能保留局部细节。

### 3.2 为什么还要 thumbnail

tile 只看局部，容易丢失整图语义。缩略图提供全局上下文，让模型同时有“细节”和“全局”。

### 3.3 为什么压缩 token

每个 tile 经过 stride-2 卷积后还有 4×4 个 token。`nn.PixelUnshuffle(2)` 把 2×2 邻域折叠到通道维：

- 空间 token 从 4×4=16 变成 2×2=4；
- 通道从 32 增加到 128；
- 总信息量不丢失，但 LLM 需要处理的视觉 token 数量减少为 1/4。

> 注意名称：PyTorch 的 `nn.PixelShuffle` 会增加分辨率、减少通道；本课要减少 token，因此使用方向相反的 `nn.PixelUnshuffle`。论文中的“pixel shuffle token compression”常泛指这种重排。

### 3.4 为什么用 2×2 tile

32×32 的 CIFAR 图像被切成 4 个 16×16 tile 和 1 个 16×16 thumbnail。真实 InternVL 会根据长宽比动态选择最多 12 个 tile；本课保留 `DynamicTiler` 的宽高比判断，用 2×2 作为方形图的选择。

## 4. 核心函数

### 4.1 `DynamicTiler.choose_grid`

根据宽高比返回网格：宽图 1×2、高图 2×1、接近方形 2×2。本课所有 CIFAR 图都是方形，因此实际走 2×2。

### 4.2 `TileEncoder`

- 共享 CNN 编码器，同时处理 tile 和 thumbnail；
- `PixelUnshuffle(2)` 把空间 token 折叠进通道；
- 平均空间特征后投影到 64 维。

### 4.3 `MiniInternVL15.forward`

把 5 个 crop 的特征重新按图像分组，求平均，再分类。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniInternVL15(d_model=64)`，19,306 参数。
- 训练：AdamW，lr=2e-3，batch=64，15 epochs。
- 结果：最终 `test_acc=0.3672`，最高单轮 accuracy 是 epoch 10 的 0.4531；测试 loss 1.8763。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 19k 参数的小模型在 tile + thumbnail 输入上能学习，最终准确率 36.72%，最高单轮 45.31%。
- 15 个 epoch 后出现过拟合：训练 loss 1.0992，测试 loss 1.8763。
- 本实验没有 OCR / 文档数据，所以不能体现 InternVL 1.5 在高分辨率文本任务上的优势；它验证的是 tile、thumbnail 和 token 压缩的接口。

## 7. 与官方实现的差异

- 官方使用 InternViT、448×448 tile、最多 12 个 tile 和全局缩略图；
- 官方视觉 token 压缩与 LLM 对齐一起训练；
- 本课用 16×16 tile、共享小 CNN 和分类头；
- 官方使用大规模 OCR/图表数据，本课仅用 CIFAR。

本地官方代码：`courses/case-library/02-vlm-families/50-internvl-1.5/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 8. 自测问题

1. 动态 tile 如何减少高分辨率输入的计算量？
2. 为什么 thumbnail 不能省略？
3. `PixelUnshuffle(2)` 对形状做了什么？
4. 为什么 token 压缩可以减少 LLM 的上下文长度？
5. tile 数量越多，OCR 质量与速度如何权衡？
6. 本课的 2×2 tile 与真实动态分辨方案有什么区别？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\50-internvl-1.5\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 InternVL](../../49-internvl/README.md) · [下一课 InternVL 2.5](../../51-internvl-2.5/README.md)。
