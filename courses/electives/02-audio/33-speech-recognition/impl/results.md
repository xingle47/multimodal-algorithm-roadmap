# 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\02-audio\33-speech-recognition\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：21.70s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda seed=0 sr=16000 hop=160 n_mels=40
frames: wave=(3, 8000) frames=(2, 51, 400) hop=160
stft: power=(3, 51, 513) n_fft=1024 hann_max_diff=2.38e-07
logmel: (3, 51, 40) n_mels=40
pure tones [300.0, 600.0, 1200.0]: stft_peak_hz=[296.9, 593.8, 1203.1] mel_peak_hz=[275.7, 622.1, 1203.9]
rhythm: rate=4Hz/noise=0.00->3.9Hz rate=8Hz/noise=0.00->8.0Hz rate=4Hz/noise=0.35->3.9Hz
ctc: log_probs=(4, 20, 6) manual=[29.8763, 19.141, 33.5269, 15.3673] ref=[29.8763, 19.141, 33.5269, 15.3673] max_abs_diff=3.81e-06
ctc example: greedy=[[1, 2]] manual=[-0.0002723934012465179] ref=[-0.0002725041704252362]
synth: train_clean=(512, 8000) train_noisy=(512, 8000) test=(256, 8000) classes=3
clf logmel-clean params=25187 train_loss=0.0000 train_acc=1.000 noise=0.0:acc=1.000 noise=0.5:acc=0.387 noise=1.0:acc=0.387 time=16.01s
clf logmel-noisy params=25187 train_loss=0.0000 train_acc=1.000 noise=0.0:acc=0.969 noise=0.5:acc=1.000 noise=1.0:acc=1.000 time=0.65s
clf raw-clean params=40067 train_loss=0.0000 train_acc=1.000 noise=0.0:acc=1.000 noise=0.5:acc=1.000 noise=1.0:acc=0.996 time=0.76s
clf raw-noisy params=40067 train_loss=0.0000 train_acc=1.000 noise=0.0:acc=1.000 noise=0.5:acc=1.000 noise=1.0:acc=1.000 time=0.77s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
