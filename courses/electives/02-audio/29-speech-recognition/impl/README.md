# 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`29`
- 阶段/性质：A · 音频与语音（选修） / elective
- 先修：01 · 基础诊断（数学·PyTorch·评测）
- 主论文：**Robust Speech Recognition via Large-Scale Weak Supervision**（2022）

## 1. 一句话目标

音频语言模型不是直接把波形喂给 LLM。语音识别要先做采样率、分帧、STFT/Mel 频谱，再选择 CTC 或 encoder-decoder 目标。Whisper 和 wav2vec 代表了弱监督大规模 ASR 与自监督语音表征两条路线。

## 2. 这节的机制实验做什么

从零实现分帧、Hanning 窗、STFT、Mel filterbank 和 log-Mel；用一个合成音频数据集（不同频率/节奏/加噪）验证频谱特征。实现 CTC loss 的前向/后向对齐或至少实现与 PyTorch CTC 的一致性检查；搭一个小 1D-conv+Transformer 音频分类/音素模型。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `hanning_window`：周期 Hanning 窗 w[n]=0.5-0.5*cos(2*pi*n/length)。
- `frame_signal`：对 (B,T) 波形中心补零后按 hop 切帧，返回 (B,F,frame_length)。
- `stft_power`：返回 (B,F,n_fft//2+1) 的功率谱，内部使用手写分帧与 Hanning 窗。
- `hz_to_mel`：HTK Mel 刻度。
- `mel_to_hz`：HTK Mel 逆变换。
- `mel_filterbank`：返回 (n_mels, n_fft//2+1) 的 HTK Mel 滤波器组。
- `mel_center_frequencies`：返回每个 Mel 滤波器的中心频率（Hz）。
- `log_mel_spectrogram`：返回 (B,F,n_mels)，即每帧 log-Mel 能量。
- `ctc_loss_manual`：log_probs (N,T,C)，targets 为拼接标签；返回每个样本的 -log P(y|x)。
- `ctc_greedy_decode`：逐帧 argmax，合并连续重复并去掉 blank。
- `synthetic_tones`：每类一个载波频率 + 随机节奏幅度调制 + 高斯噪声，返回波形与标签。
- `AudioClassifier`：卷积下采样 + 全局平均池化 + 线性分类头。
- `total_params`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\02-audio\29-speech-recognition\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 采样率、窗长、hop length 和 Mel bin 数怎样决定时间帧数与频率分辨率？
2. 为什么要用 Mel 频谱而不是直接输入波形？
3. CTC 的空白 token 如何解决对齐问题？CTC loss 与交叉熵有什么不同？
4. Whisper 的 encoder-decoder 训练目标和语言 token 如何组织？
5. wav2vec 2.0 如何通过 mask + contrastive/quantization 做自监督？
6. WER 之前如何做文本归一化？为什么标点和大小写会影响结果？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
