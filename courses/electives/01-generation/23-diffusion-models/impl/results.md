# 扩散模型基础：DDPM/DDIM、Score 与 Guidance · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\01-generation\23-diffusion-models\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：23.31s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda
data x=(4096, 2) y=(4096,) num_steps=200
params=25442
step=0000 loss=1.1257
step=0300 loss=0.3998
step=0600 loss=0.4182
step=0900 loss=0.3935
step=1200 loss=0.3817
step=1499 loss=0.2803
train_loss_last100=0.3455
sampler=DDPM-200-w1.0 time=0.116s nn_dist=0.0375 class_match=0.9473 coverage=0.0996 nn0=0.0486 nn1=0.0427
sampler=DDIM-50-w1.0 time=0.066s nn_dist=0.0331 class_match=0.9629 coverage=0.1038 nn0=0.0431 nn1=0.0418
sampler=DDIM-20-w1.0 time=0.017s nn_dist=0.0296 class_match=0.9648 coverage=0.1057 nn0=0.0383 nn1=0.0394
sampler=DDIM-10-w1.0 time=0.024s nn_dist=0.0247 class_match=0.9648 coverage=0.1096 nn0=0.0323 nn1=0.0351
sampler=DDIM-5-w1.0 time=0.003s nn_dist=0.0195 class_match=0.9629 coverage=0.0994 nn0=0.0255 nn1=0.0311
sampler=DDIM-50-w0.0 time=0.118s nn_dist=0.0763 class_match=0.5234 coverage=0.0806 nn0=0.2745 nn1=0.2739
sampler=DDIM-50-w2.0 time=0.109s nn_dist=0.0235 class_match=1.0000 coverage=0.0894 nn0=0.0259 nn1=0.0212
sampler=DDIM-50-w4.0 time=0.107s nn_dist=0.0653 class_match=1.0000 coverage=0.0288 nn0=0.0393 nn1=0.0913
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
