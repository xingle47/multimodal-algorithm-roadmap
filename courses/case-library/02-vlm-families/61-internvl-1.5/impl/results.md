# MiniInternVL15 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniInternVL15(d_model=64)`，19,306 参数
- 图块：2×2 tile + 1 张 thumbnail
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\61-internvl-1.5\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=19,306 tile_grid=2x2 thumbnail=1
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.1026 test_loss=1.9829 test_acc=0.2637
epoch=02 train_loss=1.8785 test_loss=1.7628 test_acc=0.3711
epoch=03 train_loss=1.7722 test_loss=1.7459 test_acc=0.3711
epoch=04 train_loss=1.6818 test_loss=1.6803 test_acc=0.4062
epoch=05 train_loss=1.6342 test_loss=1.6594 test_acc=0.3984
epoch=06 train_loss=1.5578 test_loss=1.6591 test_acc=0.4023
epoch=07 train_loss=1.5094 test_loss=1.5824 test_acc=0.4434
epoch=08 train_loss=1.4418 test_loss=1.9929 test_acc=0.3164
epoch=09 train_loss=1.4618 test_loss=1.6123 test_acc=0.4375
epoch=10 train_loss=1.3673 test_loss=1.6131 test_acc=0.4531
epoch=11 train_loss=1.3094 test_loss=1.6134 test_acc=0.4277
epoch=12 train_loss=1.2529 test_loss=1.7888 test_acc=0.4160
epoch=13 train_loss=1.2196 test_loss=2.0431 test_acc=0.3418
epoch=14 train_loss=1.1829 test_loss=1.7695 test_acc=0.3945
epoch=15 train_loss=1.0992 test_loss=1.8763 test_acc=0.3672
final test_loss=1.8763 test_acc=0.3672 elapsed=16.54s
```

## 验证了什么

- 32×32 图像被切成 4 个 16×16 tile，并生成 1 张 16×16 thumbnail。
- 共享 `TileEncoder` 处理 5 个 crop。
- `PixelUnshuffle(2)` 把每个 tile 的 token 从 4×4=16 压缩到 2×2=4。
- 模型最终 36.72%，最高单轮 45.31%。

## 调试记录

第一次实现误用了 `nn.PixelShuffle`，导致通道从 32 变为 8，线性层报形状错误。后来改成方向相反的 `nn.PixelUnshuffle`，它把空间 2×2 折叠到通道，才实现 token 压缩。
