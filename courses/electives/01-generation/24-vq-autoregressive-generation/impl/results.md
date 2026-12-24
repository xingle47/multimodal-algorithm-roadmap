# VQ-VAE、离散 token 与自回归视觉生成 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\01-generation\24-vq-autoregressive-generation\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：25.38s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda seed=0
images=(2048, 3, 16, 16) train=(1800, 3, 16, 16) val=(248, 3, 16, 16)
vq cfg=grad train_mse=0.12353 recon_mse=0.12474 worst_mse=0.31440 used=43/64 dead=21 usage=0.672 ppl=23.65 resets=0 time=17.67s
vq cfg=ema train_mse=0.10119 recon_mse=0.10087 worst_mse=0.25886 used=62/64 dead=2 usage=0.969 ppl=51.70 resets=0 time=1.13s
vq cfg=ema+reset train_mse=0.09864 recon_mse=0.09789 worst_mse=0.25272 used=63/64 dead=1 usage=0.984 ppl=52.30 resets=14 time=1.14s
shapes: image=(8, 3, 16, 16) z=(8, 64, 4, 4) dist=(128, 64) index=(128,) recon=(8, 3, 16, 16)
vq params=137827 codebook=64x64
ar codes=(2048, 16) train=(1800, 16) val=(248, 16)
ar transformer train_loss=1.4893 val_loss=1.9665 ppl=7.15 acc=0.444 params=76352
ar bigram val_loss=3.3857 ppl=29.54 acc=0.159
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
