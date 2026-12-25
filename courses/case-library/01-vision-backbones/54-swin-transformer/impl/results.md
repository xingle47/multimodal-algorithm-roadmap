# MiniSwin 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniSwin`，210,220 参数，两阶段，窗口 4 → 2
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\01-vision-backbones\54-swin-transformer\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=210,220
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.1707 test_loss=1.9887 test_acc=0.2617
epoch=02 train_loss=2.0174 test_loss=1.9137 test_acc=0.3086
epoch=03 train_loss=1.9223 test_loss=1.8513 test_acc=0.3223
epoch=04 train_loss=1.8317 test_loss=1.7814 test_acc=0.3535
epoch=05 train_loss=1.7984 test_loss=1.7862 test_acc=0.3457
epoch=06 train_loss=1.7423 test_loss=1.7992 test_acc=0.3281
epoch=07 train_loss=1.6807 test_loss=1.8953 test_acc=0.3008
epoch=08 train_loss=1.6293 test_loss=1.7636 test_acc=0.3379
epoch=09 train_loss=1.5724 test_loss=1.7083 test_acc=0.3535
epoch=10 train_loss=1.5141 test_loss=1.6713 test_acc=0.4004
epoch=11 train_loss=1.4496 test_loss=1.7399 test_acc=0.3828
epoch=12 train_loss=1.3957 test_loss=1.8318 test_acc=0.3652
epoch=13 train_loss=1.3502 test_loss=1.7202 test_acc=0.4004
epoch=14 train_loss=1.2904 test_loss=1.9126 test_acc=0.3496
epoch=15 train_loss=1.2876 test_loss=1.7993 test_acc=0.3906
final test_loss=1.7993 test_acc=0.3906 elapsed=19.41s
```

## 验证了什么

- PatchEmbed 把 `(B,3,32,32)` 变成 `(B,8,8,48)`。
- 窗口切分后，`WindowAttention` 在窗口内做多头自注意力。
- `shift=2` 和 `shift=1` 的移位窗口和 mask 路径能正常前向/反向。
- PatchMerging 能产生 `(B,4,4,96)` 的层级特征。
- 最终准确率 39.06%，高于随机 10%。

## 对比

| 模型 | 参数量 | 测试准确率 |
|---|---:|---:|
| MiniResNet | 308,650 | 51.76% |
| MiniViT | 75,082 | 39.84% |
| MiniSwin | 210,220 | 39.06% |

在这个只有 2048 张 CIFAR-10 图像、全部从零训练的实验里，ResNet 仍然更强。这与“卷积先验在数据少时更省样本”一致；Swin 的优势依赖更大数据、更长训练和预训练。

## 可以继续做的实验

- 去掉 shifted window，做一次消融，观察跨窗口信息的影响。
- 增加 stage3，比较层级深度。
- 加载 ImageNet 预训练 Swin 权重再微调。
- 对 `compute_mask` 的窗口区域可视化，确认不同颜色块被正确屏蔽。
