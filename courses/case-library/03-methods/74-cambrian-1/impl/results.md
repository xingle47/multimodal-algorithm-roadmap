# MiniCambrian SVA 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniCambrian(d_model=64, n_heads=4)`，50,506 参数
- 形状：fine 64 + coarse 16 = 80 tokens，SVA 输出 8 个 query
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，8 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\03-methods\74-cambrian-1\impl\run.py
```

## 实际输出

```text
device=cuda params=50,506 fine_tokens=64 coarse_tokens=16 fused=80 queries=8
epoch=01 test_loss=1.9872 test_acc=0.2656
epoch=02 test_loss=1.8739 test_acc=0.3203
epoch=03 test_loss=1.8083 test_acc=0.3262
epoch=04 test_loss=1.7698 test_acc=0.3711
epoch=05 test_loss=1.7379 test_acc=0.3633
epoch=06 test_loss=1.7307 test_acc=0.3457
epoch=07 test_loss=1.7704 test_acc=0.3652
epoch=08 test_loss=1.7086 test_acc=0.3887
final test_loss=1.7086 test_acc=0.3887 elapsed=13.29s
```

## 验证了什么

- 两条视觉流分别产生 64 和 16 个 token。
- 拼接后得到 80 个多尺度 token。
- SVA 把它压缩为 8 个 query token。
- 最终分类准确率 38.87%。
