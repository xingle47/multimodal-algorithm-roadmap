# 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`30`
- 阶段/性质：A · 音频与语音（选修） / elective
- 先修：29 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec、15 · LLaVA
- 主论文：**Qwen2-Audio Technical Report**（2024）

## 1. 一句话目标

音频-语言模型走向语音对话、音频问答和音乐理解。你需要理解 audio-text 对比学习（CLAP/AudioCLIP）、audio encoder + projector + LLM 的连接方式，以及 speech tokenizer/TTS 如何把音频离散化。

## 2. 这节的机制实验做什么

实现 audio-text contrastive 的最小训练：用合成音频事件（不同基频/节奏/加性噪声）和对应文本，训练一个小 audio encoder + text encoder，测 audio→text R@1；再实现一个音频 token 的量化器/波形重建，比较连续特征和离散 token 的表示差异。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `synthesize_waveform`：基频正弦 + 节奏包络 + 加性高斯噪声，返回 (samples,) 波形。
- `make_audio_dataset`：返回波形 (N,samples)、文本 token (N,2)、长度 (N,) 与类别 (N,)。
- `log_spectrogram`：返回 (B,n_bands,T_frames) 的对数幅度谱。
- `AudioEncoder`：二维卷积编码器，把对数谱映射为 L2 归一化向量。
- `TextEncoder`：词嵌入 + 掩码均值池化 + 投影，输出 L2 归一化向量。
- `info_nce`：同类样本互为多个正例的 InfoNCE，返回双向平均损失。
- `audio_to_text_r1`：在后验文本原型上做最近邻检索，返回 top-1 准确率。
- `VectorQuantizer`：最近邻码本 + 直通估计，返回量化特征与 VQ 损失。
- `FeatureAutoencoder`：可选 VQ 的 MLP 自编码器，用于对比连续与离散表示。
- `quantization_error`：返回 ||z - q||^2 的均值，连续模型返回 0。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\02-audio\30-audio-language-models\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. CLAP 和 CLIP 的损失结构有什么相似/不同？音频侧的负样本怎样构造？
2. AudioCLIP 为什么在图像/文本之外加入音频模态？
3. Audio Flamingo/Qwen-Audio 的 audio encoder 和 projector 怎样接到 LLM？
4. 音频 token 化（codec/speech tokenizer）为什么有离散和连续两条路线？
5. 音频问答需要什么样的时间对齐，和视频 TMRoPE 有什么联系？
6. 语音输出（TTS）与普通文本生成不同的延迟、采样率和韵律问题是什么？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
