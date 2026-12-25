# MiniInternVL3 V2PE 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 分辨率：32×32 和 16×16
- 模型：`MiniInternVL3(d_model=64, n_heads=4, n_layers=2)`，70,859 参数
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，10 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\63-internvl3\impl\run.py
```

## 实际输出

```text
device=cuda train32=(2048, 3, 32, 32) train16=(2048, 3, 16, 16)
params=70,859 V2PE=normalized_2d_sinusoidal
epoch=01 loss32=2.1394 loss16=1.9623 acc32=0.2988 acc16=0.2656
epoch=02 loss32=1.8959 loss16=1.8633 acc32=0.3066 acc16=0.3184
epoch=03 loss32=1.7906 loss16=1.7744 acc32=0.3594 acc16=0.3770
epoch=04 loss32=1.7267 loss16=1.7371 acc32=0.3301 acc16=0.3574
epoch=05 loss32=1.6400 loss16=1.6494 acc32=0.3652 acc16=0.3945
epoch=06 loss32=1.5761 loss16=1.6383 acc32=0.3789 acc16=0.3887
epoch=07 loss32=1.5200 loss16=1.5622 acc32=0.3594 acc16=0.3652
epoch=08 loss32=1.4843 loss16=1.4879 acc32=0.3926 acc16=0.3867
epoch=09 loss32=1.4173 loss16=1.4075 acc32=0.3945 acc16=0.4102
epoch=10 loss32=1.3827 loss16=1.3910 acc32=0.4004 acc16=0.3828
final acc32=0.4004 acc16=0.3828 loss32=1.6510 loss16=1.7088 elapsed=18.44s
```

## 验证了什么

- 同一套模型参数可以处理 64 个（8×8）和 16 个（4×4）视觉 token。
- 归一化 2D 正弦编码能随网格尺寸生成对应位置码。
- 最终在 32×32 上达到 40.04%，在 16×16 上达到 38.28%。
