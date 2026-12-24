# 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\03-vision-multimodal\11-multimodal-fusion\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：43.99s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda
synthetic pointer task: image token0 = one-hot(p), text[p] = bit, label = bit; neither modality alone suffices
shapes image=(4, 2, 8) text=(4, 2, 8) early=(4, 4, 32) latent=(4, 8, 32)
early_concat params=17986 loss=0.882->0.000 test_acc=1.000
late_fusion params=4834 loss=0.701->0.704 test_acc=0.494
latent_bottleneck_L1 params=26626 loss=0.712->0.001 test_acc=1.000
latent_bottleneck_L2 params=26754 loss=0.752->0.000 test_acc=1.000
latent_bottleneck_L4 params=27010 loss=1.258->0.000 test_acc=1.000
latent_bottleneck_L8 params=27522 loss=0.689->0.000 test_acc=1.000
latent_bottleneck_L16 params=28546 loss=0.691->0.000 test_acc=1.000
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
