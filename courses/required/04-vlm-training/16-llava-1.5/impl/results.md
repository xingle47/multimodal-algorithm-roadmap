# MiniLLaVA15 MLP-projector 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniLLaVA15(feature_dim=128, hidden_dim=256, llm_dim=64)`，143,808 参数
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\16-llava-1.5\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=143,808 projector=mlp 128->256->64
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.0951 test_loss=1.8674 test_acc=0.2539
epoch=02 train_loss=1.8467 test_loss=1.8526 test_acc=0.3281
epoch=03 train_loss=1.7267 test_loss=1.7418 test_acc=0.3184
epoch=04 train_loss=1.6568 test_loss=1.7195 test_acc=0.3887
epoch=05 train_loss=1.5630 test_loss=1.6595 test_acc=0.4082
epoch=06 train_loss=1.4618 test_loss=1.7187 test_acc=0.3672
epoch=07 train_loss=1.4033 test_loss=1.6777 test_acc=0.3750
epoch=08 train_loss=1.2821 test_loss=1.6943 test_acc=0.3906
epoch=09 train_loss=1.1763 test_loss=2.1027 test_acc=0.3789
epoch=10 train_loss=1.0481 test_loss=1.9290 test_acc=0.3809
epoch=11 train_loss=0.9139 test_loss=2.2672 test_acc=0.3867
epoch=12 train_loss=0.9059 test_loss=1.9302 test_acc=0.4336
epoch=13 train_loss=0.8083 test_loss=2.1916 test_acc=0.4062
epoch=14 train_loss=0.6969 test_loss=2.5997 test_acc=0.3828
epoch=15 train_loss=0.5489 test_loss=2.2554 test_acc=0.4219
final test_loss=2.2554 test_acc=0.4219 elapsed=16.59s
```

## 验证与对比

- MLP projector 输出 `(B,64)`，网络形状正常。
- 最终 test accuracy 42.19%，与 08 课线性 projector 的 44.14% 接近但略低。
- 训练 loss 0.5489，测试 loss 2.2554，说明同样过拟合。
- 08 与 09 唯一的变量是 projector，因此这个对照能说明：在小数据预算下，单纯换 MLP 并不会带来收益。
