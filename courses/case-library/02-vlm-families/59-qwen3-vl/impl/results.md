# MiniQwen3VL DeepStack 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniQwen3VL(d_model=64, n_heads=4, n_layers=2)`，83,530 参数
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\59-qwen3-vl\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=83,530 deepstack_levels=2
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.0848 test_loss=1.9554 test_acc=0.2520
epoch=02 train_loss=1.9590 test_loss=1.9015 test_acc=0.2949
epoch=03 train_loss=1.8901 test_loss=1.8082 test_acc=0.3164
epoch=04 train_loss=1.8576 test_loss=1.7911 test_acc=0.3340
epoch=05 train_loss=1.7696 test_loss=1.7461 test_acc=0.3516
epoch=06 train_loss=1.7272 test_loss=1.7172 test_acc=0.3574
epoch=07 train_loss=1.6407 test_loss=1.7031 test_acc=0.3809
epoch=08 train_loss=1.5959 test_loss=1.6609 test_acc=0.3770
epoch=09 train_loss=1.5139 test_loss=1.6858 test_acc=0.3730
epoch=10 train_loss=1.4547 test_loss=1.6685 test_acc=0.3750
epoch=11 train_loss=1.4448 test_loss=1.6248 test_acc=0.3984
epoch=12 train_loss=1.3353 test_loss=1.7337 test_acc=0.3711
epoch=13 train_loss=1.2779 test_loss=1.6979 test_acc=0.3730
epoch=14 train_loss=1.2743 test_loss=1.7771 test_acc=0.4004
epoch=15 train_loss=1.1741 test_loss=1.7120 test_acc=0.4258
final test_loss=1.7120 test_acc=0.4258 elapsed=17.81s
```

## 验证了什么

- 64 个图像 token 经过两层 ViT encoder。
- 两层输出被各自投影并加深度 embedding 后融合。
- 最终准确率 42.58%，高于随机 10%。
- 训练 loss 与测试 loss 有差距，小数据下仍过拟合。
