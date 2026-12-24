# A1 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec

> A · 音频与语音（选修）　｜　选修　｜　主论文：**Robust Speech Recognition via Large-Scale Weak Supervision**

> **提示**：5090 上跑 Whisper base 很轻松；不要一上来加载 large。音频任务先保证采样率一致（16kHz）。

## 先修

P0.1 · 基础诊断（数学·PyTorch·评测）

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

音频语言模型不是直接把波形喂给 LLM。语音识别要先做采样率、分帧、STFT/Mel 频谱，再选择 CTC 或 encoder-decoder 目标。Whisper 和 wav2vec 代表了弱监督大规模 ASR 与自监督语音表征两条路线。

## 原始论文

- **标题**：Robust Speech Recognition via Large-Scale Weak Supervision
- **作者**：Alec Radford 等（OpenAI）
- **发表**：arXiv 2022 / ICML 2023（2022）
- **arXiv**：[abs/2212.04356](https://arxiv.org/abs/2212.04356)
- **PDF**：[arxiv.org/pdf/2212.04356](https://arxiv.org/pdf/2212.04356)

## 扩展论文

- [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations (2006.11477)](https://arxiv.org/abs/2006.11477)
- [HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units (2106.07447)](https://arxiv.org/abs/2106.07447)
- [Conformer: Convolution-augmented Transformer for Speech Recognition (2005.08100)](https://arxiv.org/abs/2005.08100)
- [SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition (1904.08779)](https://arxiv.org/abs/1904.08779)
- [Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks](https://www.cs.toronto.edu/%7Egraves/icml_2006.pdf)

## 官方资源

- [Whisper 官方仓库](https://github.com/openai/whisper)
- [Hugging Face Whisper 文档](https://huggingface.co/docs/transformers/model_doc/whisper)
- [wav2vec 2.0 官方仓库（fairseq 示例）](https://github.com/facebookresearch/fairseq/tree/main/examples/wav2vec)

## 学习仓库与补充资料

- [Hugging Face Audio Course](https://huggingface.co/learn/audio-course/)
- [torchaudio ASR 教程](https://pytorch.org/audio/stable/tutorials/speech_recognition_pipeline_tutorial.html)
- [Speech Recognition with wav2vec2](https://pytorch.org/audio/stable/tutorials/speech_recognition_pipeline_tutorial.html)

## 读完要能回答

1. 采样率、窗长、hop length 和 Mel bin 数怎样决定时间帧数与频率分辨率？
2. 为什么要用 Mel 频谱而不是直接输入波形？
3. CTC 的空白 token 如何解决对齐问题？CTC loss 与交叉熵有什么不同？
4. Whisper 的 encoder-decoder 训练目标和语言 token 如何组织？
5. wav2vec 2.0 如何通过 mask + contrastive/quantization 做自监督？
6. WER 之前如何做文本归一化？为什么标点和大小写会影响结果？

## 机制实验（本地可跑）

从零实现分帧、Hanning 窗、STFT、Mel filterbank 和 log-Mel；用一个合成音频数据集（不同频率/节奏/加噪）验证频谱特征。实现 CTC loss 的前向/后向对齐或至少实现与 PyTorch CTC 的一致性检查；搭一个小 1D-conv+Transformer 音频分类/音素模型。

## 真实任务（作品集）

用 Whisper tiny/base 对 10-20 段带参考文本的公开语音做转写，计算归一化 WER、延迟、显存；比较 no-speech 阈值和 temperature fallback。若做英文/中文混合，记录语言 token 和标点差异。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Janus](../38-janus/README.md) · [下一站：音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer →](../audio-language-models/README.md)
