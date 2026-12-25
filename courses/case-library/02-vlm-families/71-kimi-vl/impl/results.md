# MiniKimiVL 2D-RoPE 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 分辨率：32×32（64 token）和 24×32（48 token）
- 模型：`MiniKimiVL(d_model=64, n_heads=4, n_layers=2)`，70,858 参数
- RoPE：head_dim=16，行/列各 8 维
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，10 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\71-kimi-vl\impl\run.py
```

## 实际输出

```text
device=cuda params=70,858 rope=2d head_dim=16
epoch=01 loss32=2.1031 loss24x32=1.9700 acc32=0.3047 acc24x32=0.3047
epoch=02 loss32=1.8871 loss24x32=1.8220 acc32=0.3359 acc24x32=0.3184
epoch=03 loss32=1.7545 loss24x32=1.7215 acc32=0.3926 acc24x32=0.3652
epoch=04 loss32=1.6146 loss24x32=1.6216 acc32=0.3789 acc24x32=0.3750
epoch=05 loss32=1.5582 loss24x32=1.5261 acc32=0.3672 acc24x32=0.3965
epoch=06 loss32=1.4677 loss24x32=1.4416 acc32=0.3809 acc24x32=0.4082
epoch=07 loss32=1.3705 loss24x32=1.3716 acc32=0.4238 acc24x32=0.4316
epoch=08 loss32=1.3163 loss24x32=1.2911 acc32=0.4043 acc24x32=0.4355
epoch=09 loss32=1.1994 loss24x32=1.2037 acc32=0.3965 acc24x32=0.3945
epoch=10 loss32=1.1636 loss24x32=1.1455 acc32=0.3965 acc24x32=0.4277
final acc32=0.3965 acc24x32=0.4277 elapsed=19.75s
```

## 验证了什么

- 同一个模型处理 32×32（64 token）和 24×32（48 token）。
- RoPE2D 对 Q/K 的行、列段分别旋转。
- 最终 acc32=39.65%，acc24x32=42.77%。
