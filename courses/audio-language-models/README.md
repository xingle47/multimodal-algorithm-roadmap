# A2 · 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer

> A · 音频与语音（选修）　｜　选修　｜　主论文：**Qwen2-Audio Technical Report**

> **提示**：Qwen2.5-Omni 的 Thinker/Talker 在原有第 39 课；本课补音频表征、CLAP 和 codec 基础。

## 先修

A1 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec、08 · LLaVA

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

音频-语言模型走向语音对话、音频问答和音乐理解。你需要理解 audio-text 对比学习（CLAP/AudioCLIP）、audio encoder + projector + LLM 的连接方式，以及 speech tokenizer/TTS 如何把音频离散化。

## 原始论文

- **标题**：Qwen2-Audio Technical Report
- **作者**：Qwen Team
- **发表**：arXiv 技术报告（2024）
- **arXiv**：[abs/2407.10759](https://arxiv.org/abs/2407.10759)
- **PDF**：[arxiv.org/pdf/2407.10759](https://arxiv.org/pdf/2407.10759)

## 扩展论文

- [CLAP: Learning Audio Concepts From Natural Language Supervision (2206.04769)](https://arxiv.org/abs/2206.04769)
- [AudioCLIP: Extending CLIP to Image, Text and Audio (2106.13008)](https://arxiv.org/abs/2106.13008)
- [Audio Flamingo: A Novel Audio Language Model with Few-Shot Learning and Dialogue Abilities (2407.04793)](https://arxiv.org/abs/2407.04793)
- [Qwen2.5-Omni Technical Report (2503.20215)](https://arxiv.org/abs/2503.20215)
- [SoundStream: An End-to-End Neural Audio Codec (2107.03312)](https://arxiv.org/abs/2107.03312)
- [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers (VALL-E) (2301.02111)](https://arxiv.org/abs/2301.02111)
- [Simple and Controllable Music Generation (MusicGen) (2306.05284)](https://arxiv.org/abs/2306.05284)

## 官方资源

- [Qwen2-Audio 官方仓库](https://github.com/QwenLM/Qwen2-Audio)
- [Microsoft CLAP 代码](https://github.com/microsoft/msclap)
- [LAION CLAP](https://github.com/LAION-AI/CLAP)

## 学习仓库与补充资料

- [Qwen2.5-Omni 官方仓库](https://github.com/QwenLM/Qwen2.5-Omni)
- [Audio Flamingo](https://github.com/NVIDIA/audio-flamingo)
- [EnCodec 官方仓库](https://github.com/facebookresearch/encodec)

## 读完要能回答

1. CLAP 和 CLIP 的损失结构有什么相似/不同？音频侧的负样本怎样构造？
2. AudioCLIP 为什么在图像/文本之外加入音频模态？
3. Audio Flamingo/Qwen-Audio 的 audio encoder 和 projector 怎样接到 LLM？
4. 音频 token 化（codec/speech tokenizer）为什么有离散和连续两条路线？
5. 音频问答需要什么样的时间对齐，和视频 TMRoPE 有什么联系？
6. 语音输出（TTS）与普通文本生成不同的延迟、采样率和韵律问题是什么？

## 机制实验（本地可跑）

实现 audio-text contrastive 的最小训练：用合成音频事件（不同基频/节奏/加性噪声）和对应文本，训练一个小 audio encoder + text encoder，测 audio→text R@1；再实现一个音频 token 的量化器/波形重建，比较连续特征和离散 token 的表示差异。

## 真实任务（作品集）

运行 Qwen2-Audio 或 Qwen2.5-Omni-3B，做 20 条音频问答（语音指令、环境音、音乐片段），比较“ASR→LLM”两阶段和端到端音频 LLM 的准确率、延迟、显存；检查中文/英文和噪声条件。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec](../speech-recognition/README.md) · [下一站：Qwen2.5-Omni →](../39-qwen2.5-omni/README.md)
