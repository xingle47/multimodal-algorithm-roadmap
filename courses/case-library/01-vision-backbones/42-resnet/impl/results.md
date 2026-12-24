# MiniResNet 运行结果

## 运行环境

- 项目：`E:\proj\llm`
- 环境：`.venv`（`--system-site-packages`，复用系统 CUDA PyTorch）
- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test，CIFAR-10 子集
- 模型：`MiniResNet(num_classes=10, base_channels=32)`，308,650 参数
- 训练：AdamW，lr 2e-3，weight_decay 1e-4，batch 64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\01-vision-backbones\42-resnet\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=308,650 mean=[0.4882507026195526, 0.480392187833786, 0.4444213807582855] std=[0.2462441474199295, 0.24244505167007446, 0.2596348822116852]
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=1.9545 test_loss=1.9599 test_acc=0.2500
epoch=02 train_loss=1.7326 test_loss=2.3669 test_acc=0.2344
epoch=03 train_loss=1.6383 test_loss=1.6297 test_acc=0.4004
epoch=04 train_loss=1.5312 test_loss=1.7321 test_acc=0.3730
epoch=05 train_loss=1.4511 test_loss=1.5816 test_acc=0.4180
epoch=06 train_loss=1.3696 test_loss=1.6138 test_acc=0.4160
epoch=07 train_loss=1.2982 test_loss=1.5529 test_acc=0.4297
epoch=08 train_loss=1.2037 test_loss=1.6565 test_acc=0.4102
epoch=09 train_loss=1.1662 test_loss=1.6889 test_acc=0.3926
epoch=10 train_loss=1.0673 test_loss=1.5362 test_acc=0.4238
epoch=11 train_loss=0.9785 test_loss=1.5682 test_acc=0.4785
epoch=12 train_loss=0.9411 test_loss=1.3817 test_acc=0.5176
epoch=13 train_loss=0.8244 test_loss=1.5574 test_acc=0.4473
epoch=14 train_loss=0.7144 test_loss=1.5227 test_acc=0.4648
epoch=15 train_loss=0.6790 test_loss=1.6093 test_acc=0.5176
final test_loss=1.6093 test_acc=0.5176 elapsed=17.21s
```

## 验证了什么

- 输入 batch `(64, 3, 32, 32)` 能通过 stem、三个残差阶段、全局池化和分类头。
- 输出 logits 形状为 `(64, 10)`，交叉熵和反向传播正常。
- 训练 loss 从 `1.9545` 降到 `0.6790`，测试准确率最终为 `0.5176`。
- 测试 accuracy 明显高于 10 类随机猜测的 0.10。
- 5090 上 15 个 epoch 用时约 17 秒，说明可以作为每课的可复跑小实验。

## 结果分析

训练 loss 0.6790，而测试 loss 1.6093，二者差距说明模型在 2048 张训练图上明显过拟合。这在预期之内：

- 数据量只有完整 CIFAR-10 的约 4%；
- 没有数据增强、Cutout、Mixup；
- 没有学习率调度；
- 15 个 epoch 已足够让 30 万参数模型记住训练集。

这个实验的意义是验证残差块和训练闭环，不是追求 SOTA。

## 后续可做

- 对比去掉 shortcut 的 plain CNN（观察退化/优化差异）。
- 加数据增强和 cosine scheduler。
- 用完整 CIFAR-10 训练，观察泛化差距是否缩小。
