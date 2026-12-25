# 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\02-audio\35-audio-language-models\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：21.45s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda
train wav=(512, 4000) spec=(512, 32, 63) tokens=(512, 2) classes=8
params=16624
R@1 random_init=0.2266
step=000 contrastive_loss=4.3355
step=100 contrastive_loss=2.1629
step=200 contrastive_loss=2.1366
step=299 contrastive_loss=2.2276
R@1 clean=1.0000 noisy=0.4453
quant continuous_mse=0.5290 discrete_mse=0.7727 quant_error=0.1797 codebook_used=33/64
elapsed=19.30s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
