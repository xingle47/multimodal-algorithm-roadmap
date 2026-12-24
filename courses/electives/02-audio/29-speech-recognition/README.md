# 29 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec

> A · 音频与语音（选修）　｜　选修　｜　主论文：**Robust Speech Recognition via Large-Scale Weak Supervision**

> **提示**：5090 上跑 Whisper base 很轻松；不要一上来加载 large。音频任务先保证采样率一致（16kHz）。

## 先修

01 · 基础诊断（数学·PyTorch·评测）

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [原始论文详解](paper/README.md)

## 为什么读它

音频语言模型不是直接把波形喂给 LLM。语音识别要先做采样率、分帧、STFT/Mel 频谱，再选择 CTC 或 encoder-decoder 目标。Whisper 和 wav2vec 代表了弱监督大规模 ASR 与自监督语音表征两条路线。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Robust Speech Recognition via Large-Scale Weak Supervision
- 作者：Alec Radford 等（OpenAI）
- 发表：arXiv 2022 / ICML 2023（2022）
- arXiv：<https://arxiv.org/abs/2212.04356>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only speech-recognition --papers`）

### 1. 研究背景与问题

语音识别系统的传统做法是把声学模型、发音词典和语言模型分开，再用约一千小时量级的人工转写数据训练。近年自监督预训练（如 wav2vec 2.0、HuBERT）能从海量无标注音频学习强音频编码器，但通常仍要针对目标任务微调解码器；而监督模型常在 LibriSpeech 等基准上训练并测试，容易在同分布数据上得到接近或超过人类的错误率，却在噪声、口音、新领域和长音频等分布外场景明显退化。论文指出，把 Machine 和人类放在同一测试集上比较，会混淆“在评测分布上训练过”与“真正泛化”这两种能力。

Whisper 要回答的是：能否用互联网上大量“音频 + 转写文本”的弱监督数据，训练一个单一的序列到序列模型，同时覆盖多语言语音识别、语音翻译、语种识别、语音活动检测和时间戳预测，并且在多数任务上不针对评测集做微调（zero-shot）就能稳健泛化？另一个问题是如何清理网页转写中的机器生成文本、错配、语言错误和重复内容，使这种规模化弱监督真正可用，而不是把噪声直接灌进模型。

### 2. 核心贡献

第一，论文构建了约 680,000 小时的多语言、多任务弱监督数据集：其中约 117,000 小时覆盖英语之外的 96 种语言，另约 125,000 小时是 X 到英语的翻译数据；原始网络音频被切分为 30 秒片段，并与对应时间段的转写文本配对，再通过语言检测、机器转写检测、去重、语种匹配和错误来源分析等清洗步骤过滤。第二，提出一个完整的 Whisper 模型家族：采用 Transformer 编码器-解码器，输入为 16 kHz、80 通道 log-Mel 频谱图；模型从 39M 的 Tiny 到 1550M 的 Large 共五档，同一架构通过规模扩展适应不同计算预算。第三，设计统一的“多任务 token 格式”：在解码器中用特殊 token 指定语言、任务（转写或翻译）、是否预测时间戳，并用时间戳 token 与文本 token 交错表示分段结果，使单模型同时完成多种语音处理任务。第四，论文在大量公开数据集上做零样本评测，与监督 LibriSpeech 模型、wav2vec 2.0/XLS-R/mSLAM 等预训练模型、商业 API 和人类转写者比较，报告在鲁棒性、长音频、翻译和准确度上接近人类；同时用规模实验、多任务迁移、文本归一化对比和长音频解码策略消融解释结果来源。

### 3. 方法与结构

输入音频统一重采样到 16,000 Hz，计算 80 通道 log 幅度 Mel 频谱图，窗口长度 25 毫秒、步长 10 毫秒；输入做全局缩放，使预训练集上近似零均值、幅度在 $[-1,1]$ 附近。编码器先用两层宽度为 3 的一维卷积（第二层步长为 2）加 GELU 做局部下采样，再加上正弦位置编码，送入若干 Transformer 编码器块；解码器使用可学习位置编码，输入与输出词嵌入绑定，并通过交叉注意力读取编码器输出。编码器和解码器宽度、层数相同；五档模型从 Tiny 的 39M 参数到 Large 的 1550M 参数，宽度从 384 到 1280、层数从 4 到 32。

给定音频 $x$ 和左右文 token $y_{<i}$，模型用标准的自回归交叉熵训练：

$$
L(\theta)=-\sum_i \log p_\theta\bigl(y_i\mid y_{<i},\operatorname{Encoder}(x)\bigr).
$$

与 CTC 不同，Whisper 不做帧级对齐或边缘化对齐路径，而是把整个输出 token 序列当作条件语言模型的生成目标。多任务由特殊 token 序列控制：解码器输入以 `<|startoftranscript|>` 开始，接着是语言 token（训练集中共 99 种语言）、任务 token（`<|transcribe|>` 或 `<|translate|>`）、是否时间戳的标记（如 `<|notimestamps|>`），然后才是输出；没有语音时输出 `<|nospeech|>`，时间戳以 20 毫秒为单位量化并与文本 token 交错，最后以 `<|endoftranscript|>` 结束。训练时还会把之前的转写文本作为条件上下文送入解码器，但对上下文部分的损失进行屏蔽，只预测其余 token；时间戳预测用于让模型在长音频中给出对齐线索。这样，语种识别、转写、X 到英语翻译、语音活动判断和时间戳估计都变成同一套 token 预测任务。

数据侧，原始音频被切成 30 秒片段并配以片段内转写。网页转写可能来自人类，也可能是机器生成，二者混合会损害翻译和识别；因此论文用启发式规则识别机器转写（例如全大写/全小写、标点风格异常、缺少逗号等），并用在原型数据上训练的音频语种检测器核对音频语言与转写语言是否一致；不一致时通常丢弃，阿拉伯语之外的情况若转写为英文则作为 X 到英语翻译样本。论文还进行文本去重，按数据源错误率与数据量做人工检查，删除质量差的来源。初始训练不使用数据增强或正则化，而依赖数据本身的多样性。Large V2 模型在之后用 2.5 倍 epoch，并加入 SpecAugment、Stochastic Depth 和 BPE Dropout 以提高稳定性。

推理和长音频需要额外策略：Whisper 一次只能看 30 秒，长音频要按时间戳预测的起点移动窗口、连续解码；为了减少重复循环和无语音误判，论文采用 5 路 beam search、温度回退、gzip 压缩率与平均对数概率阈值、无语音概率与平均对数概率联合判断、前文条件化、初始时间戳约束等启发式。它们是对模型噪声预测的补救，而不是新的训练目标。

### 4. 数据、训练与实验设置

训练集是约 680,000 小时的弱监督音频-文本对，含 117,000 小时的 96 种非英语语言和 125,000 小时的 X 到英语翻译；音频统一为 30 秒片段，包含无语音片段（以较低概率采样）用于语音活动检测。数据清洗流程包括去重、基于语种检测器的语言核对、机器生成转写过滤、低质量来源检查等。模型用 AdamW 优化，batch size 为 256 个片段，线性预热 2048 步后余弦/线性衰减到零，并以 FP16、动态损失缩放和激活检查点训练；默认只训练约两到三遍数据集，以避免过拟合，英文和多语言模型分别使用相应词表（多语言模型重新拟合 GPT-2 风格的 byte-level BPE 词表）。

评测采用零样本设置：不利用任何评测数据集的训练集做额外训练，直接在多个公开基准上测试。英文识别包括 LibriSpeech test-clean/test-other、Common Voice、TED-LIUM、Switchboard、CallHome、CHiME-6 等；多语言识别包括 Multilingual LibriSpeech、VoxPopuli、Fleurs 等；另有 CoVoST2 的 X 到英语翻译、Fleurs 的语种识别，以及白噪声和“酒吧噪声”下的鲁棒性测试。指标是 WER（经论文开发的文本归一化器处理）、BLEU（翻译）和语种识别准确率。对比对象包括 LibriSpeech 监督模型、wav2vec 2.0、XLS-R、mSLAM、Maestro、NVIDIA STT、四家商业语音识别服务以及人类转写者。作者特别指出，文本归一化会显著改变 WER，在某些数据集上甚至可降低约 50%，因此他们也用 FairSpeech 的独立归一化器检查该影响。

### 5. 主要结果与证据

零样本英文识别中，Whisper 最佳模型在 LibriSpeech test-clean 上 WER 为 2.5，约与当时现代监督基线相当；最小的 39M 模型为 6.7，也大致可与最佳监督 LibriSpeech 模型竞争。更重要的是跨数据集鲁棒性：与在 LibriSpeech 上最接近同分的一个监督模型相比，零样本 Whisper 在其他语音识别数据集上的平均相对误差降低 55.2%。在噪声鲁棒性实验中，低噪声（约 40 dB SNR）时部分在 LibriSpeech 上训练的模型更好；随着噪声增强，它们迅速退化；在酒吧噪声下 SNR 低于 10 dB 时，全部 14 个 LibriSpeech 相关模型都明显差于 Whisper。长音频方面，Whisper 在七个长音频数据集上超过最佳开源模型，并在多数情况下优于商业服务；与人类转写相比，计算机辅助转写比 Whisper 低 1.15 个百分点，纯人工转写仅低不到一个百分点，分布上二者非常接近。

多语言任务的结果并不都占优：Whisper 在 Multilingual LibriSpeech、VoxPopuli 等低资源多语言基准上表现有竞争力，超过 XLS-R、mSLAM 等；零样本 CoVoST2 X 到英语翻译取得 29.1 BLEU，超过此前最好结果，作者将其归因于预训练集中约 68,000 小时相关语言方向的翻译数据（而 CoVoST2 训练集仅约 861 小时）。在最低资源语言组上，Whisper 比 mSLAM 高 6.7 BLEU，但在最高资源组上并没有超过 Maestro 和 mSLAM。语种识别则是弱项：在 Fleurs 上它比监督最优低 13.6%；Fleurs 的 102 种语言中有 20 种不在 Whisper 训练语言内，因此准确率上界只有 80.4%，在重叠的 82 种语言上 Whisper 为 80.3%。分析实验还显示：模型规模增大能持续提升多语言识别、翻译和语种识别，但英语识别接近人类水平后趋于饱和；把训练数据从 0.5% 增到 8% 再到全量，性能随数据量上升；多任务/多语言联合训练在小模型、较少计算量时出现负迁移，而在大模型和大规模计算下转为正迁移。Whisper 与通用文本归一化器的对比也表明，其归一化优势部分来自对英文缩写、数字和标点格式的匹配，这类指标设计需要审慎解读。

### 6. 局限与影响

论文第 6 节自己列出了主要局限。第一，剩余错误并不主要是“听错”：长音频解码中会出现重复循环、漏掉开头或结尾几个词，以及完全脱离音频的“幻觉”转写；论文用 beam search、温度回退、无语音阈值等启发式缓解，但认为更好的解码策略、微调或强化学习可能才治本。第二，非英语语言性能仍差，尤其许多语言训练数据少于 1,000 小时；预训练数据受英语互联网数据来源支配，低资源语言和口音覆盖不足。第三，论文只系统研究零样本能力，未充分研究微调后的表现及其与鲁棒性的权衡，也未比较不同微调方式。第四，Whisper 的鲁棒性到底来自编码器、解码器还是大型多任务训练尚不清楚，论文提出可用无解码器的 CTC 模型或对比实验来分离。第五，语言识别不是强项（Fleurs 上显著落后），长音频依赖时间戳和窗口启发式，H 窗边界、重叠情况和时间戳误差可能传播；20 毫秒时间戳是近似的，且模型不直接做说话人分离。此外，网络数据的版权与隐私、语种检测误判（如把英语音频当成其他语言，影响翻译数据质量）、文本归一化可能过拟合 Whisper 输出风格、以及商业评测中部分系统可能见过公开测试集等问题，都限制了结论的外推。

影响方面，Whisper 把“大规模弱监督 + 多任务序列到序列”推成了语音识别的重要路线，代码和模型开放后被广泛用作开源转写基线、语音翻译和长音频处理组件；它的数据清洗与评测方法也影响了后续语音基础模型，许多音频语言模型直接用 Whisper 编码器或特征作为音频前端。它同时推动了“零样本鲁棒性”而非单一同分布 WER 的评测视角：论文用人类转写对比、跨数据集误差、噪声退化和长音频测试展示鲁棒性，这些做法被后续工作沿用。但它也提醒我们，规模化的网页监督有语言、文化和口音偏差，且转写系统的幻觉与安全风险需要在实际部署中监控。

### 7. 阅读路线与思考题

先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`；扩展论文、官方代码和更多资料见课程 README 的“扩展论文”和“官方资源”。阅读顺序建议是：第 2.1 至 2.3 节的数据处理、模型和 multitask 格式，第 2.4 节的训练细节，第 3.3 至 3.9 节的英文、多语言、翻译、语种识别、噪声、长音频和人类对比结果；再读第 4.1 至 4.5 节的模型规模、数据规模、多任务迁移、文本归一化和长音频解码策略，以及第 6 节的局限。附录 A/C 可用来核对评测数据集和文本归一化规则。可以继续阅读 wav2vec 2.0、HuBERT 以及 Conformer、SpecAugment 等扩展材料，比较“自监督编码器加微调”与“大规模弱监督多任务预训练”两条路线。

需要特别区分：Whisper 不是 CTC 模型，而是编码器-解码器加交叉熵；课程 `impl/` 中的 Mel/CTC 机制实验是帮助理解前端与对齐原理的教学手段，不能当作 Whisper 的训练或评测结果，也不要把其中的合成数据准确率与论文指标混用。思考题：为什么网页弱监督需要那么复杂的清洗步骤？多任务 token 序列中语言、任务、时间戳和无语音标记分别怎样控制解码？零样本 WER 与同分布监督 WER 的差别说明了什么？为什么 CoVoST2 上高资源语言没有超过此前模型，而低资源语言提升很大？Whisper 的语言识别为什么反而弱？长音频中 beam search、温度回退和各种阈值分别解决了哪类错误，又可能引入什么新错误？如果让你评估一个语音系统，你会如何设计文本归一化、噪声测试和跨域测试，避免把“同分布拟合”误当成鲁棒性？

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

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：28 · Janus](../../01-generation/28-janus/README.md) · [下一站：30 · 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer →](../30-audio-language-models/README.md)
