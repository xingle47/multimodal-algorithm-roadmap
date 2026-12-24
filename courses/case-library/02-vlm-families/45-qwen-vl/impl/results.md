# MiniQwenVL 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniQwenVL(d_model=64, n_heads=4, num_queries=8)`，38,026 参数
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\45-qwen-vl\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=38,026 queries=8
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.1524 test_loss=1.9611 test_acc=0.2500
epoch=02 train_loss=1.9659 test_loss=1.9364 test_acc=0.2656
epoch=03 train_loss=1.8983 test_loss=1.8246 test_acc=0.3359
epoch=04 train_loss=1.8167 test_loss=1.7303 test_acc=0.3750
epoch=05 train_loss=1.7205 test_loss=1.6835 test_acc=0.3926
epoch=06 train_loss=1.7242 test_loss=1.7278 test_acc=0.3750
epoch=07 train_loss=1.5997 test_loss=1.6502 test_acc=0.3984
epoch=08 train_loss=1.5550 test_loss=1.6741 test_acc=0.3848
epoch=09 train_loss=1.5371 test_loss=1.6942 test_acc=0.3594
epoch=10 train_loss=1.4902 test_loss=1.7344 test_acc=0.3379
epoch=11 train_loss=1.4397 test_loss=1.6037 test_acc=0.3926
epoch=12 train_loss=1.4038 test_loss=1.7014 test_acc=0.3945
epoch=13 train_loss=1.3401 test_loss=1.6111 test_acc=0.4082
epoch=14 train_loss=1.2945 test_loss=1.7402 test_acc=0.3906
epoch=15 train_loss=1.2810 test_loss=1.6817 test_acc=0.4004
final test_loss=1.6817 test_acc=0.4004 elapsed=16.68s
```

## 验证了什么

- 64 个图像 token 能加上 2D 正弦位置编码。
- 8 个可学习 query 能通过交叉注意力从图像 token 抽取信息。
- adapter 输出 `(B,8,64)`，经过平均池化后完成 10 类分类。
- 最终准确率 40.04%，高于随机 10%。
