# MiniQwen2.5VL 窗口注意力运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniQwen2_5VL(d_model=64, n_heads=4, n_window_layers=2, window_size=4)`，108,426 参数
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\58-qwen2.5-vl\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=108,426 window_size=4 local_blocks=2 global_blocks=1
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.1098 test_loss=1.9728 test_acc=0.2676
epoch=02 train_loss=1.9855 test_loss=1.8960 test_acc=0.2949
epoch=03 train_loss=1.8834 test_loss=1.8323 test_acc=0.2988
epoch=04 train_loss=1.8199 test_loss=1.7980 test_acc=0.3496
epoch=05 train_loss=1.7110 test_loss=1.7308 test_acc=0.3613
epoch=06 train_loss=1.6210 test_loss=1.6593 test_acc=0.3945
epoch=07 train_loss=1.5482 test_loss=1.6769 test_acc=0.3770
epoch=08 train_loss=1.4850 test_loss=1.6838 test_acc=0.3789
epoch=09 train_loss=1.4377 test_loss=1.6542 test_acc=0.4082
epoch=10 train_loss=1.3308 test_loss=1.7210 test_acc=0.3965
epoch=11 train_loss=1.2458 test_loss=1.7136 test_acc=0.4023
epoch=12 train_loss=1.2470 test_loss=1.7683 test_acc=0.3574
epoch=13 train_loss=1.1220 test_loss=1.8546 test_acc=0.4180
epoch=14 train_loss=1.0296 test_loss=1.7844 test_acc=0.4121
epoch=15 train_loss=0.9394 test_loss=1.8447 test_acc=0.4199
final test_loss=1.8447 test_acc=0.4199 elapsed=17.80s
```

## 验证了什么

- 8x8=64 个图像 token 被切成 4 个 4x4 窗口。
- 每个窗口独立做 `nn.MultiheadAttention`，再通过 `GlobalBlock` 做全局交互。
- 最终分类准确率 41.99%，高于随机 10%。
- 模型参数 108,426，训练 15 epochs 用时 17.80 秒。
