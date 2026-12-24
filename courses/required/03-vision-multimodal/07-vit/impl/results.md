# MiniViT 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniViT(image_size=32, patch_size=4, d_model=64, n_heads=4, n_layers=2, dropout=0.1)`
- 优化：AdamW，lr 2e-3，weight_decay 1e-4，batch 64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\07-vit\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=75,082 patches=64
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.1060 test_loss=1.9512 test_acc=0.2617
epoch=02 train_loss=1.9448 test_loss=1.9420 test_acc=0.2734
epoch=03 train_loss=1.8990 test_loss=1.8125 test_acc=0.3184
epoch=04 train_loss=1.8211 test_loss=1.7772 test_acc=0.3438
epoch=05 train_loss=1.7624 test_loss=1.8685 test_acc=0.3125
epoch=06 train_loss=1.7110 test_loss=1.7739 test_acc=0.3535
epoch=07 train_loss=1.6635 test_loss=1.7023 test_acc=0.3906
epoch=08 train_loss=1.6275 test_loss=1.6850 test_acc=0.3848
epoch=09 train_loss=1.5602 test_loss=1.6567 test_acc=0.3906
epoch=10 train_loss=1.5527 test_loss=1.7438 test_acc=0.3555
epoch=11 train_loss=1.5138 test_loss=1.6286 test_acc=0.4023
epoch=12 train_loss=1.4492 test_loss=1.6482 test_acc=0.3945
epoch=13 train_loss=1.4145 test_loss=1.5634 test_acc=0.4434
epoch=14 train_loss=1.4010 test_loss=1.6704 test_acc=0.4160
epoch=15 train_loss=1.3780 test_loss=1.6637 test_acc=0.3984
final test_loss=1.6637 test_acc=0.3984 elapsed=16.93s
```

## 验证了什么

- 输入 `(64,3,32,32)` 经 patch embedding 得到 64 个 image token。
- 加上 cls token 后序列长度变为 65，位置编码形状匹配。
- Transformer block、残差、LayerNorm、MLP 能正常前向和反向。
- 最终分类头输出 `(64,10)`，训练 loss 从 `2.1060` 降到 `1.3780`。
- 测试 accuracy 为 `0.3984`，高于 10 类随机猜测的 0.10。

## 结果分析

与同数据的 MiniResNet（51.76%）相比，ViT 只有 39.84%。原因：

- 卷积自带局部性和平移先验，小数据更省样本；
- ViT 依赖全局注意力，缺少强先验，需要更多数据/预训练；
- 本实验从零训练，没有大规模图像预训练；
- 因此这个结果反而验证了 ViT 的“数据饥渴”特性。

## 后续可做

- 加载预训练 ViT 权重再微调；
- 用完整 CIFAR-10 或更大数据训练；
- 加数据增强、Mixup、CutMix；
- 比较不同 patch size、d_model、层数的变化。
