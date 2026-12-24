# 29 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec 知识点与原理讲解

## 1. 这课解决什么问题

音频语言模型不能直接把原始波形当作语言模型的 token。语音识别（ASR）要把一段波形变成文本，基本链路是：统一采样率、分帧、加窗、做 STFT、取功率谱、映射到 Mel 滤波器组、取对数得到 log-Mel 特征，再交给声学模型；训练目标则有 CTC 和 encoder-decoder attention 等路线。本课还要对比两种路线：Whisper 代表“大规模弱监督”的 encoder-decoder ASR，wav2vec 2.0/HuBERT 代表“自监督语音表征 + 下游微调”。要回答的问题包括：采样率、窗长、hop 和 Mel 数如何决定帧数与分辨率；为什么用 Mel；CTC 的 blank 如何解决对齐、CTC loss 与交叉熵有何不同；Whisper 的目标和语言 token 如何组织；wav2vec 的 mask + contrastive/quantization 如何进行；WER 前怎么做文本归一化。机制实验从零实现分帧、Hanning 窗、STFT、Mel 与 log-Mel，在合成音频上验证，并手写 CTC 前向与 PyTorch CTC 对照。

## 2. 前置知识

需要基础数字信号处理：采样、Nyquist 频率、离散傅里叶变换、STFT、窗函数；需要 softmax、交叉熵、序列建模、softmax 归一化维度；需要知道 PyTorch 的 `fft.rfft`、`unfold`、`Conv1d` 和 CTC 接口的输入形状约定。还要知道“序列对齐”的含义：文本长度通常小于音频帧数，同一音素可以占多个帧，插入空白、重复 token 都可以表示同一种对齐方式。不需要先学完语音学，但应理解音素、词、标点的长度不同。

## 3. 核心概念与公式

给定采样率 $\mathrm{sr}$、波形长度 $T$、窗长 $L$、hop $H$。本课先做中心补零 $L//2$，使帧数 $F=1+T//H$；每帧是长度 $L$ 的向量。Hanning 窗为

$$
w[n]=0.5-0.5\cos(2\pi n/L),\quad 0\le n<L.
$$

分帧后加窗做 rfft，得到复频谱 $(B,F,n_{\mathrm{fft}}/2+1)$，功率谱 $P=|\mathrm{Re}|^2+|\mathrm{Im}|^2$。频率分辨率由 $\mathrm{sr}/n_{\mathrm{fft}}$ 决定，时间步进由 $\mathrm{hop}/\mathrm{sr}$ 决定。Mel 刻度（HTK）为

$m(f)=2595\cdot\log_{10}(1+f/700)$，逆变换 $f=700\cdot(10^{m/2595}-1)$。

在 Mel 域等距放 $n_{\mathrm{mels}}+2$ 个点，转回 Hz 后构造一系列三角滤波器，组成滤波器组 $B_{\mathrm{mel}}\in\mathbb{R}^{n_{\mathrm{mels}}\times(n_{\mathrm{fft}}/2+1)}$；log-Mel 为

$$
X=\log(\mathrm{clamp}(P\cdot B_{\mathrm{mel}}^\top, 1\mathrm{e}{-6}))\in\mathbb{R}^{B\times F\times n_{\mathrm{mels}}}.
$$

Mel 压缩高频带宽，接近人耳对频率的非线性感知，同时降低特征维度；但只保留幅度谱的滤波结果，丢掉相位，不能用波形细节做精确重建。

CTC 解决“输入帧数多于输出标签、且对齐未知”的问题。设声学模型输出 $\mathrm{log\_probs}\in\mathbb{R}^{N\times T\times C}$，其中 $C$ 是词表大小（含 $\mathrm{blank}=0$）。目标 $y=(y_1,\dots,y_L)$ 被扩展成 $2L+1$ 个状态：

$$
l'=(\mathrm{blank}, y_1, \mathrm{blank}, y_2, \dots, \mathrm{blank}, y_L, \mathrm{blank}).
$$

前向变量 $\alpha_t(s)$ 表示前 $t$ 帧落在状态 $s$ 的对数概率。初始化 $\alpha_0(0)=\log p(\mathrm{blank})$，若 $L>0$ 则 $\alpha_0(1)=\log p(y_1)$，其余为 $-\infty$。递推时允许停在 $s$、从 $s-1$ 来、或在满足“$s\ge2$、当前状态不是 $\mathrm{blank}$、且 $l'_s$ 与 $l'_{s-2}$ 不同”时从 $s-2$ 跳来，然后加上当前帧发射概率 $\log p_t(l'_s)$。终止时取最后两个状态（有标签时）的 $\mathrm{logsumexp}$，损失为负对数概率。CTC 对所有对齐路径求和，因此不需要帧级标签；交叉熵则要求每个位置有确定标签，二者不是同一个目标。贪心解码是每帧取 argmax，合并连续重复，再去掉 blank。

Whisper 用弱监督的大规模语音-文本对训练 encoder-decoder：输入 log-Mel，encoder 建模音频，decoder 用 cross-attention 生成文本 token，并在序列中组织语言、任务、时间戳等特殊 token；推理时用采样/束搜索并处理无语音阈值、温度回退等。wav2vec 2.0 先自监督：对 latent 帧做 mask，用上下文表示去对比被 mask 位置的正样本与干扰项，目标通常是量化后的离散单元；HuBERT 用聚类得到的隐单元作为 mask 预测目标。它们解决“无标注语音如何学到好表征”，再在下游用少量标注微调。

## 4. 模型结构 / 算法流程与数据流

本课数据流：`synthetic_tones` 生成 $(N,8000)$ 波形（16 kHz、0.5 s），三个类别对应 300/600/1200 Hz 载波，叠加随机节奏幅度调制和高斯噪声。`frame_signal` 中心补零后 `unfold` 得到 $(B,F,400)$；`stft_power` 默认 $n_{\mathrm{fft}}=512$ 得 257 个频点，本课 `run.py` 使用 $n_{\mathrm{fft}}=1024$，因此结果为 513 个频点；`mel_filterbank` 得到 $(n_{\mathrm{mels}},257)$ 或 $(n_{\mathrm{mels}},513)$ 的滤波器组，默认 $n_{\mathrm{mels}}=40$；`log_mel_spectrogram` 输出 $(B,F,40)$。`AudioClassifier` 用 `Conv1d` 下采样、ReLU、沿时间做全局平均池化，再线性分类。`ctc_loss_manual` 逐样本、逐帧做上述前向递推，返回 $(N,)$ 的损失；`ctc_greedy_decode` 返回每个样本的 token 列表。Whisper 的完整结构则是 log-Mel→audio encoder→decoder（自回归）→文本 token；wav2vec 2.0 是 waveform→卷积特征编码器→mask→Transformer→对比/量化预测头→下游分类。

## 5. 训练目标与推理流程

机制实验做了三组对照：log-Mel 特征上训练分类器、原始波形上训练分类器，各用 clean 或 noisy 训练集；用测试集在不同噪声水平下评估。结果：帧形状 $(2,51,400)$，STFT $(3,51,513)$，log-Mel $(3,51,40)$；纯音 300/600/1200 Hz 的 STFT 峰值约 296.9/593.8/1203.1 Hz，Mel 峰值约 275.7/622.1/1203.9 Hz；4 Hz 和 8 Hz 节奏在无噪声下重建为 3.9 Hz、8.0 Hz，4 Hz 加噪声 0.35 后仍约为 3.9 Hz。手写 CTC 与 PyTorch CTC 的最大绝对误差为 3.81e-06；4 个样本的损失两边一致，示例的贪心解码为 [1,2]。分类器参数量：log-Mel 版 25,187，原始波形版 40,067；训练集干净时 log-Mel 分类器在测试噪声 0/0.5/1.0 下准确率为 1.000/0.387/0.387，训练集含噪时为 0.969/1.000/1.000；原始波形版本在干净训练和含噪训练下都接近 1.000。这说明在合成任务上，训练分布是否覆盖噪声和特征选择都会影响泛化，不能简单得出“Mel 一定优于原始波形”。

真实 ASR 的推理：CTC 可在每帧取最大概率后合并去重，实际系统常用 beam search 加语言模型；Whisper 用 encoder-decoder 自回归解码，配合无语音阈值、温度回退、时间戳和语言指定；WER 前要做文本归一化（大小写、标点、缩写、数字、空格），否则表面错误会被高估。wav2vec 路线通常是先自监督预训练，再用标注数据微调或做线性探针。

## 6. 关键设计取舍与常见误区

第一，采样率必须一致（本课 16 kHz）；训练和推理采样率不一致会让频谱分布整体偏移。第二，窗长、hop、n_fft 决定时间/频率分辨率：窗越长频率分辨率越高但时间定位越差，hop 越小时间分辨率越高但帧数和计算量越大；n_fft 通常不小于窗长，补零只改变频点密度，不增加真实频率分辨率。第三，Mel 频谱压缩频率、降维并对能量取 log，适合声学建模，但会丢相位和部分细节；原始波形保留全部信息，却需要更大的模型和数据来学滤波器。第四，CTC 假设输出单调、允许重复和 blank，且各帧条件独立；它不建模语言上下文，需要语言模型或更强的声学模型补足；标签长度必须不超过有效帧数，blank 过多会造成“峰值塌缩”，需要调参和正则化。第五，交叉熵需要帧级对齐；CTC 对所有对齐求和，所以同一个标签序列的不同对齐都被当作同一概率，这正是它无需强制对齐的原因。第六，Whisper 是大规模弱监督路线的代表，但本课只是阅读提示，没有运行官方模型；不要声称它的具体数值或 SOTA。第七，wav2vec 的自监督目标是学表征，不是直接学文本；mask 后要预测量化单元或对比正样本，下游微调方式会影响结果。第八，WER 前归一化很重要：标点、大小写和空格的差异会显著改变编辑距离；跨语言、混合语言和带口音数据还要检查语言 token 与文本规范化设定。第九，本课合成音频、toy 分类和手写 CTC 只验证公式和形状，不能当作真实 ASR 复现。

## 7. 与本课机制实验的对应

`hanning_window` 实现周期 Hanning 窗；`frame_signal` 做中心补零与 `unfold`；`stft_power` 用 rfft 得到功率谱；`hz_to_mel`/`mel_to_hz`/`mel_filterbank`/`mel_center_frequencies` 实现 Mel 刻度与三角滤波器；`log_mel_spectrogram` 串起整条特征链路；`ctc_loss_manual` 和 `ctc_greedy_decode` 对应 CTC 前向与解码；`AudioClassifier` 是 1D 卷积分类器。`impl/results.md` 中的核对点：`frames=(2,51,400)`、`stft power=(3,51,513)`、`logmel=(3,51,40)`，说明 $F=1+T//\mathrm{hop}$、$n_{\mathrm{fft}}=1024$（结果里 $n_{\mathrm{fft}}=1024$ 对应 513 个频点）与 Mel bin 数的形状关系；手写 CTC 与参考实现 `max_abs_diff=3.81e-06`，是正确性检查而不是精度指标。与论文差异见 `impl/README.md`：这里是 CPU/单卡可复跑的最小机制实验，数据是合成音频，网络和训练步数远小于 Whisper/wav2vec，不能当作论文复现或 SOTA 结果。

## 8. 自测与论文阅读提示

合上讲义回答 README 的六个问题：采样率/窗长/hop/Mel 数如何决定时间帧数与频率分辨率；为什么用 Mel 而不是直接输入波形；CTC 的 blank 如何解决对齐、CTC loss 与交叉熵的区别；Whisper 的 encoder-decoder 目标和语言 token；wav2vec 2.0 的 mask + contrastive/quantization；WER 前的文本归一化。阅读 Whisper 论文《Robust Speech Recognition via Large-Scale Weak Supervision》（arXiv:2212.04356）时，重点看弱监督数据、encoder-decoder 训练目标、语言/任务 token 和解码策略；阅读 wav2vec 2.0（arXiv:2006.11477）和 HuBERT（arXiv:2106.07447）时，重点看 mask 预测、对比损失、量化目标与微调设置；可再看 Conformer（arXiv:2005.08100）和 SpecAugment（arXiv:1904.08779）。建议动手手算一个 $L=1$、$T=3$ 的 CTC 前向，并解释为什么最终只取最后两个状态；再比较 log-Mel 与原始波形在同一噪声分布下的差异。
