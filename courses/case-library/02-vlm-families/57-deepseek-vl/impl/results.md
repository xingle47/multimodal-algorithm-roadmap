# MiniDeepSeekVL 混合视觉编码器运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 配置：semantic / detail / hybrid，各 8 epochs
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\57-deepseek-vl\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
config mode=semantic params=61,322
mode=semantic epoch=01 test_loss=1.9361 test_acc=0.2559
mode=semantic epoch=02 test_loss=1.9431 test_acc=0.2852
mode=semantic epoch=03 test_loss=1.7631 test_acc=0.3438
mode=semantic epoch=04 test_loss=1.7158 test_acc=0.3887
mode=semantic epoch=05 test_loss=1.7260 test_acc=0.4102
mode=semantic epoch=06 test_loss=1.7342 test_acc=0.3809
mode=semantic epoch=07 test_loss=1.5792 test_acc=0.4121
mode=semantic epoch=08 test_loss=1.6366 test_acc=0.4082
final mode=semantic test_loss=1.6366 test_acc=0.4082 elapsed=15.98s
config mode=detail params=61,322
mode=detail epoch=01 test_loss=1.9584 test_acc=0.2891
mode=detail epoch=02 test_loss=2.0688 test_acc=0.2715
mode=detail epoch=03 test_loss=1.7833 test_acc=0.3281
mode=detail epoch=04 test_loss=1.7837 test_acc=0.3516
mode=detail epoch=05 test_loss=1.6903 test_acc=0.3848
mode=detail epoch=06 test_loss=1.6720 test_acc=0.3730
mode=detail epoch=07 test_loss=1.6166 test_acc=0.3652
mode=detail epoch=08 test_loss=1.6526 test_acc=0.3691
final mode=detail test_loss=1.6526 test_acc=0.3691 elapsed=0.66s
config mode=hybrid params=121,930
mode=hybrid epoch=01 test_loss=1.9925 test_acc=0.2617
mode=hybrid epoch=02 test_loss=1.8030 test_acc=0.3086
mode=hybrid epoch=03 test_loss=1.6870 test_acc=0.4102
mode=hybrid epoch=04 test_loss=1.6842 test_acc=0.4004
mode=hybrid epoch=05 test_loss=1.6286 test_acc=0.3848
mode=hybrid epoch=06 test_loss=1.6294 test_acc=0.4316
mode=hybrid epoch=07 test_loss=1.6096 test_acc=0.4160
mode=hybrid epoch=08 test_loss=1.5465 test_acc=0.4453
final mode=hybrid test_loss=1.5465 test_acc=0.4453 elapsed=0.85s
summary:
mode=semantic params=61,322 test_acc=0.4082
mode=detail params=61,322 test_acc=0.3691
mode=hybrid params=121,930 test_acc=0.4453
```

> 时间说明：同一进程内第一次训练承担 CUDA 初始化开销，因此 semantic 的 15.98s 与后面两配置约 0.7~0.9s 不可直接比较速度。
