# MiniBLIP2 Q-Former 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniBLIP2(d_model=64, n_heads=4, num_queries=4, num_layers=2)`，158,026 参数
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\13-blip-2\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=158,026 queries=4
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.1725 test_loss=1.9525 test_acc=0.2480
epoch=02 train_loss=1.9511 test_loss=1.8633 test_acc=0.2773
epoch=03 train_loss=1.8507 test_loss=1.8571 test_acc=0.2910
epoch=04 train_loss=1.7753 test_loss=1.7337 test_acc=0.3418
epoch=05 train_loss=1.6777 test_loss=1.7186 test_acc=0.4023
epoch=06 train_loss=1.5976 test_loss=1.6070 test_acc=0.4297
epoch=07 train_loss=1.5141 test_loss=1.7676 test_acc=0.4082
epoch=08 train_loss=1.4646 test_loss=1.6115 test_acc=0.4414
epoch=09 train_loss=1.3895 test_loss=1.6170 test_acc=0.4219
epoch=10 train_loss=1.3218 test_loss=1.6258 test_acc=0.4160
epoch=11 train_loss=1.2129 test_loss=1.6473 test_acc=0.4434
epoch=12 train_loss=1.1125 test_loss=1.7097 test_acc=0.4199
epoch=13 train_loss=1.0604 test_loss=1.7615 test_acc=0.4277
epoch=14 train_loss=1.0238 test_loss=1.7821 test_acc=0.4141
epoch=15 train_loss=0.9020 test_loss=1.8512 test_acc=0.4160
final test_loss=1.8512 test_acc=0.4160 elapsed=18.61s
```

## 验证了什么

- ImageEncoder 输出 `(B,64,64)` 的图像 token。
- Q-Former 将图像 token 压成 `(B,4,64)` 的 query 表示。
- query 自注意力和 query→图像交叉注意力能正常反传。
- 分类准确率 41.60%，高于随机 10%；说明 query 摘要保留了图像类别信息。
- 参数 158,026，15 个 epoch 用时 18.61 秒。

## 结果分析

训练 loss 0.9020、测试 loss 1.8512，说明模型过拟合。原因：

- 数据只有 2048 张；
- 图像编码器没有预训练；
- Q-Former 与图像编码器一起从零训练；
- 原论文的解冻/冻结策略不是这样。

下一课开始实现 LLaVA 的视觉-语言连接器，可以把 Q-Former 与 projector 两种连接方式做对照。
