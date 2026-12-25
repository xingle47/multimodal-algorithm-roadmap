# 视觉自监督：对比学习与掩码建模 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\03-vision-multimodal\09-self-supervised-vision\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：23.25s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda
data train=(1024, 3, 32, 32) test=(256, 3, 32, 32) classes=10
contrastive step=00 nt_xent=5.1095 info_nce=4.4231 sym=4.4231 view=(128, 3, 32, 32) feature=(128,128) proj=(128, 64) sim=(256,256)
contrastive step=30 nt_xent=2.5214 info_nce=1.9114 sym=1.9116 view=(128, 3, 32, 32) feature=(128,128) proj=(128, 64) sim=(256,256)
contrastive step=59 nt_xent=2.2668 info_nce=1.6776 sym=1.6786 view=(128, 3, 32, 32) feature=(128,128) proj=(128, 64) sim=(256,256)
linear_probe train_acc=0.6182 test_acc=0.3984 contrastive_time=14.7s
supervised step=00 ce=2.3714 feature=(128, 128)
supervised step=59 ce=1.7706 feature=(128, 128)
supervised train_acc=0.3691 test_acc=0.3711
mae patches=(1024, 16, 192) mask_ratio -> masked_mse
mae mask_ratio=0.25 visible=12/16 masked_mse=0.0461 recon=(128, 16, 192)
mae mask_ratio=0.50 visible=8/16 masked_mse=0.0481 recon=(128, 16, 192)
mae mask_ratio=0.75 visible=4/16 masked_mse=0.0487 recon=(128, 16, 192)
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
