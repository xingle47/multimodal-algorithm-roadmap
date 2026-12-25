# MiniSeedVL Native-Resolution + MoE 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 分辨率：32×32（64 token）和 24×32（48 token）
- 模型：`MiniSeedVL(d_model=64, n_heads=4, n_layers=2)`，137,422 参数
- MoE：4 experts，top_k=2
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，10 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\70-seed1.5-vl\impl\run.py
```

## 实际输出

```text
device=cuda params=137,422 experts=4 top_k=2
epoch=01 loss32=2.1813 loss24x32=2.0224 acc32=0.2598 acc24x32=0.2695
epoch=02 loss32=1.9469 loss24x32=1.8889 acc32=0.3184 acc24x32=0.3242
epoch=03 loss32=1.8386 loss24x32=1.7859 acc32=0.3281 acc24x32=0.2910
epoch=04 loss32=1.7583 loss24x32=1.7531 acc32=0.3125 acc24x32=0.3340
epoch=05 loss32=1.6851 loss24x32=1.6421 acc32=0.3164 acc24x32=0.3477
epoch=06 loss32=1.6392 loss24x32=1.6298 acc32=0.3047 acc24x32=0.3398
epoch=07 loss32=1.5774 loss24x32=1.5787 acc32=0.3887 acc24x32=0.4258
epoch=08 loss32=1.5182 loss24x32=1.4760 acc32=0.3145 acc24x32=0.3613
epoch=09 loss32=1.4944 loss24x32=1.4456 acc32=0.3945 acc24x32=0.4238
epoch=10 loss32=1.3717 loss24x32=1.3599 acc32=0.3770 acc24x32=0.3906
final acc32=0.3770 acc24x32=0.3906 elapsed=23.78s
```

## 验证了什么

- 32×32 图像产生 64 个 token，24×32 图像产生 48 个 token，同一个模型都可以处理。
- 每个 token 只激活 4 个专家中的 top-2 个。
- 2D sincos 位置编码适用于不同尺寸的 patch 网格。
- 最终 acc32=37.70%，acc24x32=39.06%。
