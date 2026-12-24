# 30 · 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer

> A · 音频与语音（选修）　｜　选修　｜　主论文：**Qwen2-Audio Technical Report**

> **提示**：Qwen2.5-Omni 的 Thinker/Talker 在原有第 31 课；本课补音频表征、CLAP 和 codec 基础。

## 先修

29 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec、15 · LLaVA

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

音频-语言模型走向语音对话、音频问答和音乐理解。你需要理解 audio-text 对比学习（CLAP/AudioCLIP）、audio encoder + projector + LLM 的连接方式，以及 speech tokenizer/TTS 如何把音频离散化。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

音频-语言模型要打通“声音”和“语言”两种表示，服务语音对话、音频问答、音乐理解和语音生成。它包含几条不同路线：audio-text 对比学习（CLAP、AudioCLIP）把音频和文本映射到同一嵌入空间，用检索/零样本分类；audio encoder + projector + LLM（Audio Flamingo、Qwen-Audio）把音频特征接到语言模型上下文里做问答；语音 tokenizer/codec（SoundStream、EnCodec 等）把波形离散化成 token，便于自回归建模或 TTS。本课重点理解 CLAP 与 CLIP 损失的相似/差异、音频侧负样本怎么构造、AudioCLIP 为何加入音频模态、audio encoder 和 projector 如何接 LLM、音频 token 化的离散与连续两条路线、音频问答的时间对齐、以及语音输出的延迟/采样率/韵律问题。机制实验在合成音频事件上训练 audio/text encoder 做对比学习，并比较连续特征与 VQ 离散特征的重建。

## 2. 前置知识

需要 CLIP 对比学习的基本框架：两个 encoder、L2 归一化、相似度矩阵、对称的 InfoNCE 损失、温度 $\tau$；需要 embedding、线性/MLP 投影、VQ-VAE 的码本与直通估计（straight-through）；需要 Transformer/LLM 以及 LLaVA 式 projector 的直觉。还要知道 STFT/log-Mel 的音频特征表示，以及为什么音频的帧率、时间对齐和文本 token 不是天然一致的。

## 3. 核心概念与公式

设一批 $B$ 条音频和 $B$ 条文本，音频编码器输出 $A\in\mathbb{R}^{B\times d}$、文本编码器输出 $T\in\mathbb{R}^{B\times d}$，均做 L2 归一化。相似度 $S=AT^\top/\tau\in\mathbb{R}^{B\times B}$。标准 CLIP 式对比损失为

$$
L=-\frac{1}{2B}\sum_i\left[\log\frac{\exp(S_{ii})}{\sum_j\exp(S_{ij})}+\log\frac{\exp(S_{ii})}{\sum_j\exp(S_{ji})}\right],
$$

其中对角是正样本，其他 batch 内文本是负样本。CLAP 沿用同样结构，只是把视觉 encoder 换成音频 encoder，用自然语言描述监督音频概念；AudioCLIP 把音频、图像和文本三模态放进一个联合空间，图像-文本仍是对比对齐，音频加入后可以互相检索。音频侧的负样本主要来自 batch 内其他样本；如果同一音频有多个等价文本（或同类样本很多），会出现“假负样本”，本课用标签宽松处理。

本课不是用一条音频对一个文本，而是 8 个类别的合成音频，每个类别有固定的两个文本词（频率词 + 节奏词）。`info_nce` 的做法是：$S=AT^\top/\tau$，对每行做 log-softmax，用 `same = labels_i == labels_j` 构造 $(B,B)$ 正例掩码，把该行所有正例的对数概率求平均；再对列做同样操作，最后取双向平均。这更接近监督式的多正例 InfoNCE，能避免同类不同文本被当成负样本。温度 $\tau$ 越小，相似度分布的对比越尖锐，但过小可能导致训练不稳；$\tau$ 是 CLAP/CLIP 的关键超参。

音频 token 化有两条路线。连续路线保留 encoder 的帧级特征（如 $f(t)\in\mathbb{R}^{D}$），用于 regressor、扩散模型或 projector 接 LLM；离散路线用一个可学习码本 $E\in\mathbb{R}^{K\times D}$，对潜变量 $z$ 找最近码字：

$$
q=E_{\operatorname{argmin}_k\|z-E_k\|^2},
$$

并训练

$$
L_{\mathrm{VQ}}=\|\mathrm{sg}(q)-z\|^2+\beta\|z-\mathrm{sg}(q)\|^2.
$$

第一项让码本靠近 encoder 输出，第二项（承诺损失）让 encoder 输出靠近所选码字；$\mathrm{sg}$ 是 stop-gradient。反向时用直通估计 $z_q=z+(q-z).\mathrm{detach}()$：前向传 $q$，梯度按恒等传回 $z$。离散 token 便于语言模型式自回归、TTS 和流式压缩；连续特征往往重建质量更高、避免量化误差，但需要别的生成/建模方式。Qwen2-Audio 等音频 LLM 通常走“音频 encoder → projector → LLM token 空间”的路线：把音频特征下采样/投影到与文本 embedding 相同的维度，再和文本 token 拼接，由 LLM 做指令跟随；Audio Flamingo 也使用音频 encoder + projector/适配器。时间对齐上，音频帧、文本 token、视频帧有各自的时间刻度，需要在位置编码或特征拼接时对齐；Qwen2.5-Omni 的 TMRoPE 就把时间作为位置的一轴。

语音输出（TTS）与普通文本生成不同：输出是波形或离散语音 token，存在采样率、codec 帧率、音素/韵律、停顿、流式延迟问题。自回归生成语音 token 时，模型还要保证 token 序列可解码为连续音频；实时对话需要低延迟，不能等整句生成完再合成，通常要分块、缓存和声码器流式输出。

## 4. 模型结构 / 算法流程与数据流

本课数据流：`synthesize_waveform` 生成基频正弦（如 120/240/480/960 Hz）加二次谐波、节奏包络和加性高斯噪声，返回 $(\mathrm{samples},)$；`make_audio_dataset` 返回波形 $(N,4000)$、文本 token $(N,2)$、长度 $(N,)$ 和类别 $(N,)$，共 8 类（4 频率 $\times$ 2 节奏）。`log_spectrogram` 用 $n_{\mathrm{fft}}=256$、$\mathrm{hop}=64$ 的 STFT，取幅度、转置后用 `adaptive_avg_pool1d` 把频率压到 32 个 band，再取 log，输出 $(B,32,T_{\mathrm{frames}})$；结果里 train spec=$(512,32,63)$。`AudioEncoder` 是 2D 卷积（$1\to16\to16$）加 $4\times4$ 自适应池化，flatten 后线性到 $\mathrm{embed\_dim}=48$ 并 L2 归一化；`TextEncoder` 是词嵌入 + 掩码均值池化 + 线性投影到 48 维并归一化；`info_nce` 计算多正例对称对比损失；`audio_to_text_r1` 用每个类别的文本原型做最近邻检索，返回 audio→text top-1 准确率，这不是生成文本。`VectorQuantizer` 实现码本、VQ loss、直通估计和码字使用数；`FeatureAutoencoder` 可选 VQ，用于比较连续和离散 latent 的重建质量。`quantization_error` 返回潜变量到最近码字的均方距离。

## 5. 训练目标与推理流程

对比训练：AdamW 优化 audio/text encoder 和投影层，最小化 InfoNCE。结果中 `contrastive_loss` 从 4.3355 降到约 2.16/2.14，最后一步 2.2276 略有回升；`R@1 random_init=0.2266`，训练后 clean 音频 `R@1=1.0000`、noisy 音频 `R@1=0.4453`。这验证了合成音频上音频-文本对齐可以学出来，但噪声会明显破坏检索；这不是自然语音或真实音乐上的结论。自编码器对比：连续特征 `continuous_mse=0.5290`，离散 VQ 特征 `discrete_mse=0.7727`，量化误差 `quant_error=0.1797`，码本使用 33/64。离散模型的重建误差更高，符合“量化有损”的直觉；但离散 token 可能更适合后续自回归建模。

推理时，检索用归一化后的音频 embedding 和文本 embedding 做点积；音频问答要先由 audio encoder 提取特征，projector 对齐到 LLM 的 token 空间，再与问题文本拼成序列，由 LLM 生成答案；TTS 则是先生成语音 token 或持续潜变量，再由 codec/声码器还原波形。延迟上，encoder 的帧率、projector 的下采样、LLM 的自回归步数、声码器的分块都会累积；采样率不一致会导致音高/时长错乱，需要统一 16 kHz 或模型约定的采样率。

## 6. 关键设计取舍与常见误区

第一，CLAP 的损失结构类似 CLIP，但音频侧的“文本”更复杂：可以是事件标签、自然语言描述或音乐属性；负样本来自 batch，若同一事件的描述有多个，要避免假负样本。本课用标签构造多正例，是一种简化。第二，温度 $\tau$ 控制对比分布；$\tau$ 太小、batch 太小都会导致优化困难或训练不稳，batch 大小本身也是 CLIP 类方法的超参。第三，AudioCLIP 在图像/文本之外加入音频，不是简单“多一个 encoder”，而是要把三种模态对齐到同一空间；这带来更强的跨模态检索能力，也增加数据和训练难度。第四，音频 LLM 的关键不只是 encoder，还有 projector 和训练配方：audio encoder 的输出是帧序列，projector 决定下采样率和与文本 token 的对应关系；时间分辨率太低会丢失事件/韵律信息，太高则 token 太多、LLM 上下文压力大。第五，连续 vs 离散：离散 token 可用自回归/LLM、码率可控、便于流式，但有量化误差和码本塌缩风险；连续特征重建好，但需要连续生成模型。码本使用率、dead code、码率都是要监控的指标，不能只看重建 MSE。第六，音频问答需要时间对齐：音频事件发生的时间、问题中的“先/后/同时”以及视频时间轴要对齐；这与视频 TMRoPE 的“统一时间位置”是同一类问题。第七，语音输出除了内容，还有说话人、情感、韵律、停顿、采样率；TTS 的评价不能用文本困惑度代替，流式场景还要看首包延迟和中断体验。第八，本课是合成事件、小 encoder、简化 VQ，结果不能当作 CLAP/Qwen-Audio 或真实 TTS 的复现。

## 7. 与本课机制实验的对应

`make_audio_dataset`、`log_spectrogram`、`AudioEncoder`、`TextEncoder`、`info_nce`、`audio_to_text_r1` 对应 audio-text 对比学习链路；`VectorQuantizer`、`FeatureAutoencoder`、`quantization_error` 对应连续/离散表示对比。`impl/results.md` 的实际输出：train wav=$(512,4000)$、spec=$(512,32,63)$、tokens=$(512,2)$、classes=8、params=16,624；`R@1 random_init=0.2266`，训练后 `R@1 clean=1.0000`、`noisy=0.4453`；`continuous_mse=0.5290`、`discrete_mse=0.7727`、`quant_error=0.1797`、`codebook_used=33/64`。这些数字验证了对比损失能让音频和文本在合成类别上对齐、噪声会伤害检索、VQ 引入量化误差且并非所有码字都被使用。与论文实现的差异见 `impl/README.md`：这里用合成音频事件、512 条训练数据和 16,624 参数的小模型，不是 Qwen2-Audio/CLAP 的大规模训练，也没有音频问答和 TTS；不要把 toy R@1 当作真实模型指标。

## 8. 自测与论文阅读提示

合上讲义回答 README 的六个问题：CLAP 与 CLIP 的损失相似/差异，音频负样本如何构造；AudioCLIP 为什么加入音频模态；Audio Flamingo/Qwen-Audio 的 audio encoder 和 projector 如何接 LLM；音频 token 化为什么有离散和连续两条路线；音频问答需要什么时间对齐、和视频 TMRoPE 的联系；TTS 与文本生成在延迟、采样率、韵律上的差异。阅读《Qwen2-Audio Technical Report》（arXiv:2407.10759）看音频 encoder、projector、多任务训练数据与 audio prompt；阅读 CLAP（arXiv:2206.04769）和 AudioCLIP（arXiv:2106.13008）看对比目标；再读 SoundStream（arXiv:2107.03312）、VALL-E（arXiv:2301.02111）和 MusicGen（arXiv:2306.05284）理解 codec/语音 token 生成。自测时能写出 InfoNCE 的矩阵形状、解释每个 batch 内哪些是正例/负例，并手算一个 VQ 的最近邻与 straight-through 梯度方向。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Qwen2-Audio Technical Report
- 作者：Qwen Team
- 发表：arXiv 技术报告（2024）
- arXiv：<https://arxiv.org/abs/2407.10759>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only audio-language-models --papers`）

### 1. 研究背景与问题

音频语言模型要连接语音、声音事件、音乐等音频信号与自然语言，用于语音理解、音频问答、声音事件识别、音乐分析和语音对话。此前的 Qwen-Audio 已经用大规模音频-文本数据训练了统一的音频语言模型，但依赖分层标签（hierarchical tags）区分不同任务和数据集：预训练时不同数据配不同的任务标签，后训练/推理时又使用指令数据，二者格式不一致；标签体系本身复杂，任务定义和用户语言之间存在鸿沟，限制了指令跟随和泛化。另一方面，真实用户希望在“语音聊天”中用语音直接对话，也希望让模型分析一段包含语音、背景声、多人说话和语音指令的混合音频，这两种交互方式不应该要求用户显式选择模式或写系统提示。

Qwen2-Audio 要回答的问题是：能否用自然语言 prompt 取代复杂的分层标签，使预训练、监督微调和推理尽可能处在同一个“音频条件 + 文本指令”格式下？能否在扩大训练数据的基础上，让一个音频编码器加语言模型同时支持自由语音对话和音频分析两类交互，并通过指令微调与偏好优化提高指令跟随、事实性和行为可控性？论文是一个技术报告，重点在系统、数据配方、训练阶段和评测，而不是提出全新的音频编码器结构。

### 2. 核心贡献

第一，论文提出 Qwen2-Audio：包含音频编码器和大语言模型，音频编码器基于 Whisper-large-v3 初始化，语言模型为 Qwen-7B，总参数约 8.2B；它接收音频与文本输入并输出文本，可执行语音识别、语音翻译、语音情感识别、声音事件分类、音乐与声音理解，以及语音对话。第二，论文把预训练中的分层任务标签改成自然语言 prompt：不同任务和数据集直接使用描述任务的自然语言，而不是专用层级标签，使预训练更接近指令微调和推理时的格式；作者报告这改善了泛化与指令跟随，并进一步扩大了数据规模。第三，定义并联合训练两种交互模式：Audio Analysis（音频分析）和 Voice Chat（语音聊天）。用户不需要系统提示来切换模式：在音频分析中用户可以给音频加文本或语音指令，模型分析其中内容；在语音聊天中用户可以像对话助手一样用语音或文本交流。第四，在监督微调阶段提升数据的数量、质量和复杂度，并加入直接偏好优化（DPO），用人类标注的好/坏回答对优化事实性和行为对齐；最后在 ASR、S2TT、SER、VSC 和 AIR-Bench 等 13 个数据集上评测，报告在多类音频理解任务上优于 Qwen-Audio 和同类 LALM，并在 AIR-Bench 语音、声音、音乐和混合音频聊天基准上取得领先。

### 3. 方法与结构

设输入音频为 $a$，文本指令/历史为 $x$。模型的条件生成目标可以写为

$$
P_\theta\bigl(x_t\mid x_{<t},\operatorname{Encoder}_\phi(a)\bigr),
$$

即用音频编码器输出表示作为条件，与之前的文本 token 一起自回归预测下一个文本 token；训练时最大化这一条件概率。音频处理采用 16 kHz 采样，计算 128 通道 log-Mel 频谱图，窗口 25 毫秒、步长 10 毫秒；音频编码器初始化自 Whisper-large-v3，并在其后使用步长为 2 的池化层降低序列长度，使每个编码器输出帧大致对应原音频的 40 毫秒。语言模型为 Qwen-7B，接收音频表示和文本 token，目标输出是文本，不包含语音 token 生成。与把音频分类成固定标签或只做检索的对比学习模型不同，Qwen2-Audio 的生成端是语言模型，因此可以回答开放式问题、遵循复合指令。

训练分三阶段。预训练阶段以大量“音频-文本”数据训练，把 Qwen-Audio 使用的层级标签替换为自然语言 prompt，并扩大数据规模；目标是让模型学习音频和文本之间的通用对应，同时尽量使输入格式与后续指令阶段一致。监督微调阶段构造更高质量、更复杂的指令数据，既有语音识别、翻译、音频描述、声音/音乐分析等单-task 样本，也有对话式指令；Audio Analysis 与 Voice Chat 两种模式被联合训练，而不是用两套模型或两套系统提示。直接偏好优化阶段收集带有人类偏好判断的样本：输入 $x$ 包括音频与指令，$y_w$ 是更符合事实或指令的回答，$y_l$ 是较差回答，优化

$$
L_{\mathrm{DPO}}=-\mathbb{E}_{(x,y_w,y_l)\sim D}\left[\log\sigma\left(\beta\log\frac{P_\theta(y_w\mid x)}{P_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{P_\theta(y_l\mid x)}{P_{\mathrm{ref}}(y_l\mid x)}\right)\right],
$$

其中 $P_{\mathrm{ref}}$ 是参考模型，$\beta$ 控制相对参考模型的偏离。该目标直接偏好高质量回答，而不需要先单独训练一个显式奖励模型。

推理时的行为由输入格式和指令决定，而不是由外部系统开关决定。用户可以在音频中包含一条语音指令，例如先有键盘声再问“这是什么声音”；模型要同时判断哪部分是内容、哪部分是指令并回答；也可以在多轮中切换音频和文本输入。两类模式共享同一权重与解码过程，论文强调“没有 system prompt 来切换模式”。不过，这要求模型从数据中学会解析音频中的指令段，并在对话历史中保持上下文；它并不等于任意复杂的开放域音频推理都已被解决。

### 4. 数据、训练与实验设置

预训练数据覆盖多种音频类型与任务：自动语音识别、语音到文本翻译、语音情感识别、人声/声音分类、音频描述、音乐与一般声音理解、混合音频等；论文报告相比 Qwen-Audio 扩大了数据量，并给出各来源小时数的统计图，但主文没有把每一类数据的精确规模逐项列出。数据预处理把所有音频统一到 16 kHz、128 通道 Mel，并使用 25 ms 窗和 10 ms 步长。监督微调数据经过质量控制和复杂度筛选，以提升指令跟随；DPO 数据由人类判断“好/坏”回答对构成。

评测覆盖 13 个数据集，任务包括：ASR（LibriSpeech、Common Voice 15、Fleurs、AISHELL-2 等）、S2TT（CoVoST2 多个方向）、SER（MELD）、VSC（VocalSound）、以及 AIR-Bench Chat 的语音、声音、音乐和混合音频子集。指标分别为 WER、BLEU、准确率和 GPT-4 评分（0 至 10 分）。基线包括 Whisper-large-v3、Qwen-Audio、SALMONN、SpeechVerse、SpeechLLaMA、SpeechT5、SpeechNet、SLM-FT、Paraformer、MMSpeech、WavLM、CLAP、Pengi，以及 Gemini-1.5-pro 等闭源/开源模型；评测数据被排除在训练集之外。评测设置有两个重要细节：论文说明 Qwen2-Audio 在 Fleurs 上是零样本，但在 Common Voice 15 上**不是**零样本；而 Whisper 在两者上的结果都是零样本。另外，Gemini-1.5-pro 在 AIR-Bench 上因安全策略拒答，参与统计的样本减少了约五分之一，因此该项比较需要谨慎。论文还展示了多段真实语音、声音和音乐案例，说明其解析混合音频指令的定性能力。

### 5. 主要结果与证据

在英文和多语言 ASR 上，Qwen2-Audio 报告 LibriSpeech test-clean 1.6%、test-other 3.6% 的 WER；Common Voice 15 的英语、中文、粤语、法语 WER 分别为 8.6%、6.9%、5.9%、9.6%；AISHELL-2 在 Mic、iOS、Android 三个测试集上为 3.0%、3.0%、2.9%；Fleurs 中文零样本 WER 为 7.5%，略优于 Whisper-large-v3 的 7.7%，论文也强调这一项双方都是零样本。语音翻译 CoVoST2 上，en-de、de-en、en-zh、zh-en 的 BLEU 分别为 29.9、35.2、45.2、24.4，高于 Qwen-Audio 的 25.1、33.9、41.5、15.7；es-en、fr-en、it-en 为 40.0、38.5、36.3，论文称在七个方向整体上优于基线。

声音与音乐方面，VocalSound 人声分类准确率为 0.9392，高于 Qwen-Audio 的 0.9289、Pengi 的 0.6035 和 CLAP 的 0.4945；MELD 语音情感识别准确率为 0.553，与 Qwen-Audio 的 0.557 基本持平且略低于后者，并未在所有任务上胜出。AIR-Bench 音频聊天基准的 GPT-4 得分为：语音 7.18、声音 6.99、音乐 6.79、混合音频 6.77；Qwen-Audio 对应为 6.47、6.95、5.52、6.08，Gemini-1.5-pro 对应为 6.97、5.49、5.06、5.27（且 Gemini 样本减少）。论文据此声称在音频中心的指令跟随基准上取得当时领先，并特别指出在语气、音乐和混合音频分析上明显改善。整体看，证据主要来自与上一代 Qwen-Audio 及各专项模型的横向对比，以及大量定性案例；报告没有把“自然语言 prompt、数据扩展、SFT 质量、DPO”各自的贡献做完全独立的系统消融，因此观察到的提升不能全部归因于其中某一个因素。

### 6. 局限与影响

第一，作为技术报告，它的实验更像系统评测而不是受控研究：自然语言 prompt、数据扩展、复杂 SFT 和 DPO 同时引入，缺少逐项消融，难以量化每一项的边际收益；模型规模 8.2B、音频编码器来自 Whisper-large-v3，也无法与轻量级专用模型直接比较成本。第二，模型只输出文本，不支持语音生成，也不是真正的全模态模型；它不能处理图像/视频，不能生成语音，不能做实时流式对话，语音聊天仍是“音频输入、文本输出”的交互。第三，音频通常被池化到约 40 毫秒一帧，细粒度时间信息、多人说话分离、音高/韵律细节以及对极长音频的处理能力都受编码器和上下文长度限制；虽然能分析混合音频中的语音指令，不等于具备可靠的说话人日志、时间戳或精确声学事件定位。第四，评测设置存在需要留意的差异：Common Voice 15 不是零样本，AIR-Bench 中 Gemini 的样本受安全策略影响，且 GPT-4 打分、自动指标和数据集选择都有局限；MELD 等任务上并没有超过 Qwen-Audio，说明“全面提升”并不成立。第五，训练数据来自多种网络音频和抓取语料，语言/口音/音乐风格覆盖不均，版权、许可、隐私与数据偏差需要治理；DPO 依赖人工偏好标注，标注成本和标注者偏好也会影响事实性、语气与安全性。最后，音频语言模型在医疗、法律、安全监测等高风险场景的误答和幻觉需要人工复核，报告没有给出部署层面的安全评估。

影响方面，Qwen2-Audio 的自然语言 prompt 预训练、两种交互模式的联合训练和无 DPO 之外的偏好对齐，为后续音频语言模型提供了可复用的配方；它演示了 Whisper 编码器 + Qwen LLM 的适配方式，并推动音频问答、混合音频理解等能力进入统一模型。后续 Qwen2.5-Omni 在更大规模上把图像、视频、音频和流式语音生成统一起来，也直接延续了 Qwen2-Audio 的音频编码、自然语言 prompt 和指令跟随思路（这些后续改进不属于本文结果）。它的案例和失败点也提示：要让音频模型真正“听懂指令”，关键不仅是 ASR 准确率，还包括解析混合音频中的指令、保持对话模式一致性、以及评测时不只看自动指标。

### 7. 阅读路线与思考题

先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`；扩展论文、官方代码和更多资料见课程 README 的“扩展论文”和“官方资源”。阅读本文时先看“Methodology”中的公式和模型架构：音频经过什么编码器、输出帧率为什么降到约 40 毫秒、语言模型如何以它为条件；再看预训练、SFT 和 DPO 三阶段以及“Audio Analysis 与 Voice Chat 不用系统提示切换”的设计；最后读评测表，逐列区分 ASR、S2TT、SER、VSC 和 AIR-Bench，注意 Common Voice 15 非零样本与 Gemini 样本减少这两个脚注。可以对照 Qwen-Audio 理解“分层标签”与“自然语言 prompt”的差别，再读 CLAP、AudioCLIP 理解对比学习式音频-文本对齐，并与本报告“音频编码器 + LLM 生成文本”的路线区分；若继续关注语音生成，则再读语音 tokenizer、SoundStream 或 Qwen2.5-Omni 等后续工作。

思考题：为什么用自然语言 prompt 替代层级标签可能缩小预训练与指令微调的差距，同时会带来哪些标签信息丢失？公式中的音频表示应该如何与文本 token 拼成一个序列？为什么说两个交互模式“没有 system prompt”也是风险——如果用户想明确指定分析还是聊天，模型如何判断？DPO 为什么需要参考模型 $P_{\mathrm{ref}}$，$\beta$ 变大或变小时对齐会发生什么？在 MELD 上 Qwen2-Audio 没有超过 Qwen-Audio，这说明了什么？Common Voice 15 的非零样本评测与 Fleurs 的零样本评测分别能支持什么结论？课程 `impl/` 中的音频分类、对比检索和 VQ 重构只是音频表示与对齐的 toy 机制，不能代表 Qwen2-Audio 的 8.2B 模型、指令跟随或 AIR-Bench 成绩。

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

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：29 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec](../29-speech-recognition/README.md) · [下一站：31 · Qwen2.5-Omni →](../31-qwen2.5-omni/README.md)
