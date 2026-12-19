# Qwen2.5-Omni Technical Report

> 中英双语精读材料 · 第 39 课 `39-qwen2.5-omni` · P2 · 统一与全模态

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Qwen2.5-Omni Technical Report
- **中文课程:** 第 39 课 · Qwen2.5-Omni
- **Authors:** Jin Xu, Zhifang Guo, Jinzheng He, Hangrui Hu, Ting He, Shuai Bai 等（Qwen Team）
- **Venue / 发表:** arXiv 2025 / 技术报告（2025）
- **arXiv:** [2503.20215](https://arxiv.org/abs/2503.20215)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

In this report, we present Qwen2.5-Omni, an end-to-end multimodal model designed to perceive diverse modalities, including text, images, audio, and video, while simultaneously generating text and natural speech responses in a streaming manner. To enable the streaming of multimodal information inputs, both audio and visual encoders utilize a block-wise processing approach. To synchronize the timestamps of video inputs with audio, we organize the audio and video sequentially in an interleaved manner and propose a novel position embedding approach, named TMRoPE(Time-aligned Multimodal RoPE). To concurrently generate text and speech while avoiding interference between the two modalities, we propose \textbf{Thinker-Talker} architecture. In this framework, Thinker functions as a large language model tasked with text generation, while Talker is a dual-track autoregressive model that directly utilizes the hidden representations from the Thinker to produce audio tokens as output. Both the Thinker and Talker models are designed to be trained and inferred in an end-to-end manner. For decoding audio tokens in a streaming manner, we introduce a sliding-window DiT that restricts the receptive field, aiming to reduce the initial package delay. Qwen2.5-Omni is comparable with the similarly sized Qwen2.5-VL and outperforms Qwen2-Audio. Furthermore, Qwen2.5-Omni achieves state-of-the-art performance on multimodal benchmarks like Omni-Bench. Notably, Qwen2.5-Omni's performance in end-to-end speech instruction following is comparable to its capabilities with text inputs, as evidenced by benchmarks such as MMLU and GSM8K. As for speech generation, Qwen2.5-Omni's streaming Talker outperforms most existing streaming and non-streaming alternatives in robustness and naturalness.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

在本报告中,我们展示了Quen2.5-Omni, 这是一种端对端的多式联运模式, 旨在理解多种模式, 包括文本、 图像、 音频和视频, 同时以流式方式生成文本和自然语音响应。 为使多式信息投入流流, 音频和视觉编译器都使用块状处理方法。 要将视频投入的时间标记与音频同步, 我们以互换的方式组织音频和视频, 并提议一种名为 TMRoPE 的嵌入新位置 。 为了同时生成文本和语音, 同时避免两种模式之间的干扰, 我们建议使用 textbf{ Thinker-Talker} 结构。 在这个框架中, 深思家功能作为大型语言模型, 由发音器直接使用隐藏的图像显示为输出。 智者与对话者之间, 以最终版本的语音- Q 模式被设计成, 以最终端端端对调的语音- ROM 指令进行模拟。 以可比较的 O- hal- hold 格式向外演算, 将快速的音频- hor- hold- 格式向 Q- sal- sal- sal- hold- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- smod- sal- sal- sal- sal- sal- sal- sal- sal- saldaldald- sal- smald- sald- saldald- sald- sald- smald- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sald- sal- sal- sald- sald- mad- madal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal- sal-

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Qwen2.5-Omni 处理文本、图像、音频和视频，并能流式输出文本与语音；重点看 Thinker-Talker 架构、TMRoPE 和音视频时间对齐。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** TMRoPE 把位置从 M-RoPE 的 (height, width) 扩展为 (time, height, width)：文本/音频只有时间轴，视频帧既有时间也有 2D patch 位置；不同模态在同一个时间轴上对齐。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| TMRoPE / M-RoPE | 多模态旋转位置编码 | 在时间、高度、宽度等维度上扩展的旋转位置编码。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| autoregressive | 自回归 | 按顺序根据前文预测下一个 token。 |
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
文本 prompt "what is this?" (13 chars) → text tokens, positions (t=0..12, h=0, w=0)
CIFAR 图 → 4 个平移帧 → FrameEncoder(8x8 conv) → 每帧 4x4=16 个 video tokens
4 个平移帧 → 4x4 灰度池化 → 每帧 16 维伪音频 → AudioEncoder → 1 个 audio token
按时间交错：
  [text tokens] + [audio_0, video_0*16] + ... + [audio_3, video_3*16]
→ 每层执行 TMRoPE 旋转到 Q/K
→ Transformer × 2 → mean pool → 10 类
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
RESULT monotonic=True aligned=True test_acc=0.3633 elapsed=17.92s
```

**中文结果解读：**

- 时间为 0..16 共 17 个取值，整个 81-token 序列上的时间坐标非递减；
- 音频帧 f 与视频帧 f 的 16 个 patch token 都使用相同的 `t`，对齐检查为 True；
- 分类准确率 36.33% 是在伪视频帧和伪音频上的玩具结果，不代表 Qwen2.5-Omni 真实全模态能力；
- 本课的主要验证对象是 TMRoPE 的位置语义，而不是语音生成质量。

**局限与差异 / Limitations & differences：**

- 官方 Qwen2.5-Omni 有 Thinker/Talker、真实音频编码器、视觉编码器、TMRoPE 多模态训练和流式语音解码；
- 本课没有真实音频、没有 Thinker/Talker、没有语音生成和流式调度；
- 伪音频由图像灰度池化得到，伪视频帧由位移生成；
- 只保留最小 3D RoPE 和音视频时间对齐。

本地官方代码：`courses/39-qwen2.5-omni/code/Qwen2.5-Omni/`；项目：<https://github.com/QwenLM/Qwen2.5-Omni>。

## 7. Reading Questions / 读后问题

1. Thinker 和 Talker 各自负责什么？
2. TMRoPE 如何把音频、视频和文本的时间位置统一起来？
3. 流式语音生成为什么要求 token 级延迟控制？
4. 音频编码器和视觉编码器的特征如何对齐到文本空间？
5. Omni 模型在训练数据和推理调度上比纯 VLM 多了什么？

## 8. Links / 相关链接

- [本课 README](../README.md)
- [实现说明](../impl/README.md)
- [核心实现](../impl/core.py)
- [运行脚本](../impl/run.py)
- [真实结果](../impl/results.md)
- [论文元数据](README.md)
- [论文原文与中英对照策略](../../../docs/paper-bilingual-policy.md)
- [课程总览](../../README.md)

返回 [课程 README](../README.md) · [课程总览](../../README.md)。
