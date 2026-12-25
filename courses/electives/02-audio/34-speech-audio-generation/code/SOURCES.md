# 本课代码与资料来源

本课程的实现是离线教学代码，不下载数据或权重、不访问网络。`impl/core.py`、`impl/run.py` 和 [reference.py](reference.py) 均为本课程为讲解机制而编写的 PyTorch 代码，不是上游项目的拷贝。

## 原始论文

- [Tacotron: Towards End-to-End Speech Synthesis](https://arxiv.org/abs/1703.10135) — Yuxuan Wang, RJ Skerry-Ryan, Daisy Stanton, Yonghui Wu, Ron J. Weiss, Navdeep Jaitly, Zongheng Yang, Ying Xiao, Zhifeng Chen, Samy Bengio, Quoc Le, Yannis Agiomyrgiannakis, Rob Clark, Rif A. Saurous — Interspeech 2017. 本课 [paper/README.md](../paper/README.md) 按这篇论文的 v2 版本讲解。

## 官方项目与样例

- [google/tacotron](https://github.com/google/tacotron) — Google 的 Tacotron 项目仓库，主要提供随论文发布的音频样例；论文没有公开完整的训练代码和内部 24.6 小时训练数据。
- [Tacotron 项目页](https://google.github.io/tacotron/) — 论文中的音频样例与演示页面。
- [Tacotron 论文 PDF](https://arxiv.org/pdf/1703.10135) — 官方 arXiv 版本。

## 社区实现（非官方，仅供对照）

- [keithito/tacotron](https://github.com/keithito/tacotron) — TensorFlow 实现的 Tacotron，含公开音频样例；可对照 encoder、decoder、pre-net、post-net 和 Griffin-Lim 的工程细节。
- [r9y9/tacotron_pytorch](https://github.com/r9y9/tacotron_pytorch) — PyTorch 版本的 Tacotron 1。
- [NVIDIA/tacotron2](https://github.com/NVIDIA/tacotron2) — Tacotron 2 的 PyTorch 实现；它属于后续工作，结构（位置敏感注意力、stop token、WaveNet 声码器）与本课论文不同。

## 学习链接

- [Speech Processing for Machine Learning: Filter banks, Mel-Frequency Cepstral Coefficients (MFCCs) and What's In-Between](https://haythamfayek.com/2016/04/21/speech-processing-for-machine-learning.html) — 讲解 STFT、Mel 滤波器组与 MFCC 的入门资料。
- [Text-to-Speech with Tacotron2](https://docs.pytorch.org/audio/stable/tutorials/tacotron2_pipeline_tutorial.html) — PyTorch Audio 教程，展示文本预处理、声学模型和 WaveRNN/Griffin-Lim/WaveGlow 声码器的完整流水线。
- [AudioLM: a Language Modeling Approach to Audio Generation](https://arxiv.org/abs/2209.03143) — 音频语义 token 与声学 token 的分层自回归生成。
- [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers (VALL-E)](https://arxiv.org/abs/2301.02111) — 用神经编解码 token 和语言模型做零样本 TTS。

## 延伸阅读

- [Tacotron 2: Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884) — 位置敏感注意力、stop token、WaveNet 声码器。
- [WaveNet: A Generative Model for Raw Audio](https://arxiv.org/abs/1609.03499) — 采样级自回归波形生成。
- [HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis](https://arxiv.org/abs/2010.05646) — 高质量、较快的神经声码器。
- [High Fidelity Neural Audio Compression (EnCodec)](https://arxiv.org/abs/2210.13438) — 神经音频编解码与离散 token。
- [Griffin & Lim (1984)](https://doi.org/10.1109/TASSP.1984.1164317) — 从短时傅里叶变换幅度估计信号的经典算法。

## 本课代码说明

- [impl/core.py](../impl/core.py)：最小注意力 TTS、合成数据生成、损失函数。每个非空代码行都有中文行尾注释。
- [impl/run.py](../impl/run.py)：固定 seed 的训练/评测脚本；对比教师强制与自回归误差，CPU 约 33 秒。
- [impl/README.md](../impl/README.md)：原理、张量形状、函数说明、实验配置和与论文的差异。
- [impl/results.md](../impl/results.md)：真实运行输出与解释。
- [reference.py](reference.py)：与本课 `impl/core.py` 同源的简洁参考实现，保留音素编码器、内容注意力、解码器 RNN、每步两帧、stop head 和教师强制/自回归接口；**不需要运行**，用于对照阅读。它也不含声码器和真实音频。
