# 视频时序建模：Tubelet、时空 Attention、VideoMAE · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\03-video\32-video-temporal-modeling\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：26.57s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda
train video=(512, 1, 6, 16, 16) labels=(512,) classes=8 patches_per_frame_group=16
frame_avg      params=  5160 test_acc=0.1328
temporal_conv  params=  8264 test_acc=0.9062
joint_attn     params= 18920 test_acc=0.9688
divided_attn   params= 18920 test_acc=1.0000
mask_ratio=0.25 kept_tubes=12 recon_mse=0.0556 linear_probe_acc=0.1484
mask_ratio=0.50 kept_tubes=8 recon_mse=0.0564 linear_probe_acc=0.1641
mask_ratio=0.75 kept_tubes=4 recon_mse=0.0575 linear_probe_acc=0.1719
elapsed=24.41s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
