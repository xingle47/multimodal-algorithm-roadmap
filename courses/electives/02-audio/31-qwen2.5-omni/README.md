# 31 · Qwen2.5-Omni

> A · 音频与语音（选修）　｜　选修　｜　主论文：**Qwen2.5-Omni Technical Report**

> **提示**：本课重点是多模态时间位置编码和 Thinker/Talker 数据流；本地完整权重按显存预算选择，默认不下载 7B。

## 先修

无

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

Qwen2.5-Omni 处理文本、图像、音频和视频，并能流式输出文本与语音；重点看 Thinker-Talker 架构、TMRoPE 和音视频时间对齐。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Qwen2.5-Omni 是面向文本、图像、音频和视频的全模态模型，并能流式输出文本与语音。它要解决的不只是“把多种 encoder 拼到一个 LLM 上”，还包括：不同模态的 token 在时间上如何对齐；Thinker 和 Talker 如何分工；流式语音生成怎样控制延迟。本课重点看两个机制：Thinker/Talker 架构和 TMRoPE 时间位置编码。TMRoPE 把位置从 M-RoPE 的二维（height, width）扩展为三维（time, height, width）：文本和音频主要用时间轴，视频帧的 patch 同时有时间和二维空间位置；音频帧与对应视频帧共享时间坐标，从而对齐。机制实验实现最小的 TMRoPE，给文本、音频帧和视频帧生成时间索引，检查位置随时间的单调性与音视频对齐，并在 CIFAR 派生的伪音视频上做三模态分类。

## 2. 前置知识

需要 RoPE（旋转位置编码）：对 $Q/K$ 的维度成对旋转，角度由位置和频率决定，使注意力分数依赖相对位置；需要 Transformer 的 $Q/K/V$、缩放点积注意力、多头和 LayerNorm；需要理解 M-RoPE 给图像 token 的 (height,width) 位置。还要知道多模态 token 的基本流程：图像/音频 encoder 输出帧级特征，projector/线性层映射到语言模型维度，文本 token embedding 与多模态 token 拼成一条序列。音频和视频有各自的帧率与 token 数，时间对齐是指不同模态中“同一时刻”的 token 有一致的 time 索引。

## 3. 核心概念与公式

RoPE 把 head 维度上的向量两两配对，对位置 $\mathrm{pos}$ 的一对分量 $(x_1,x_2)$ 施加旋转：

$$
(x_1',x_2')=(x_1\cos\theta-x_2\sin\theta,\;x_1\sin\theta+x_2\cos\theta),\quad \theta=\mathrm{pos}\cdot\omega_i,
$$

其中 $\omega_i$ 是第 $i$ 对分量的频率。TMRoPE 允许一个 token 的位置是三元组 $(t,h,w)$：$\mathrm{head\_dim}=16$ 时取 $n_{\mathrm{axes}}=(4,2,2)$，即 4 个频率对用 time 坐标、2 个用 height、2 个用 width；`axis_index` 按维度选出对应坐标，pos = positions[..., axis_index]，角度$=\mathrm{pos}\cdot\mathrm{freq}$。然后对 $Q$ 和 $K$ 各自旋转，$V$ 不变；注意力分数仍按 $QK^\top/\sqrt{D}$ 计算。由于注意力只依赖旋转后的内积，位置关系被编码进 $Q/K$ 交互中。M-RoPE 已经用 $(h,w)$ 编码图像 token 的二维位置；TMRoPE 再加时间轴，才能把音频、视频帧和文本放到同一条时间线上。

本课的位置分配是：文本 prompt 有 13 个 token，位置 $t=0,\dots,12$，$h=w=0$；4 个伪视频帧，帧 $f$ 的时间 $t=13+f$，每个视频帧有 $4\times4=16$ 个 patch，位置为 $(t,h,w)$，$h,w\in\{0,\dots,3\}$；每个音频帧 1 个 token，位置 $(t,0,0)$。序列按时间交错：

[13 个文本 token] + [audio_0, video_0 的 16 个 token] + ... + [audio_3, video_3 的 16 个 token]，

总长 $13+4\times(1+16)=81$。检查结果是 time_range=(0,16)、time_values=17、monotonic=True、audio_video_aligned=True：文本和每个帧时间非递减，音频帧 $f$ 与视频帧 $f$ 的 token 共享同一 $t$。注意音频 token 是“一帧一个 token”，视频是“一帧 16 个 token”，所以扫描序列时同一时间可能有连续 17 个 token，但它们的 $t$ 相同；这属于对齐而非违反单调性。

官方系统的 Thinker 负责多模态理解：视觉/音频编码器把输入变成 token，和文本一起送入 Transformer，生成文本和内部表示；Talker 以 Thinker 的输出/表示为条件，生成语音 token（离散语音单元），再由声码器还原波形，支持流式输出。这样 LLM 推理和语音生成可以解耦，语音侧可以逐步生成，降低等待时间。音频编码器和视觉编码器的特征要经过投影/对齐进入共享维度，并通过训练让它们和文本空间兼容；官方模型还要处理时间戳、不同采样率、音频与视频帧率的差异。流式语音要求 token 级延迟控制：输入分块、缓存、增量解码，以及文本 token 到语音 token 的时间对齐，不能等整句文本完成再整体合成。

## 4. 模型结构 / 算法流程与数据流

本课 `TMRoPE` 先注册频率和 $\mathrm{axis\_index}$：$\mathrm{head\_dim}=16$ 时 frequency 有 8 个，$\mathrm{axis\_index}$ 为 4 个 0（time）、2 个 1（height）、2 个 2（width）；`apply(x, positions)` 中 $x$ 形状 $(B,H,S,D)$，$\mathrm{positions}$ 形状 $(B,S,3)$，取 $\mathrm{pos}$ $(B,S,D/2)$，算角和 $\cos/\sin$，把 $x$ 前一半与后一半配对旋转，返回 $(B,H,S,D)$。`RoPEBlock` 是 pre-norm 的 QKV 投影、TMRoPE、缩放点积注意力、输出投影和 FFN，附残差。`MiniQwen25Omni` 的 `frame_encoder` 是 $8\times8$ 卷积，每帧 $32\times32\to4\times4=16$ 个视觉 token；`audio_encoder` 把 16 维伪音频线性编码到 $D$；`modality_embedding` 区分 text/audio/video 三种类型；文本用 `text_embedding`；按时间交错后过两个 `RoPEBlock`，均值池化后接 10 类线性头。结果中 `TMRoPE prompt_tokens=13 frames=4 audio_tokens=4 video_tokens=64 seq_len=81`，与上面公式一致；`patch_grid=4x4`。官方 Qwen2.5-Omni 则是 Thinker（多模态理解 + 文本生成）和 Talker（语音 token 生成）两个模块，训练数据覆盖图像/视频/音频/文本、音频指令和全模态对话；本课没有实现 Thinker/Talker、真实音频、语音生成和流式调度。

## 5. 训练目标与推理流程

本课训练是 CIFAR 派生三模态分类：伪视频为每张图滚移 4 次得到的 4 帧，伪音频为每帧 $4\times4$ 灰度自适应平均池化得到的 16 维特征（不是真实音频）；8 个 epoch、batch=64、AdamW lr=2e-3，最终 `test_acc=0.3633`，参数 86,154。结果 `time_range=(0,16)`、`time_values=17`、`monotonic=True`、`audio_video_aligned=True`。这个实验验证的是位置语义和模态交错，分类准确率不代表 Qwen2.5-Omni 的真实能力。

官方推理包含：多模态 encoder 编码输入并加上 TMRoPE 位置；Thinker 自回归生成文本，可配合 KV/cache；Talker 生成语音 token，可能按文本块流式进行；声码器把语音 token 转成波形。流式输入时音频/视频通常分块编码，位置坐标要随块连续；Time 轴必须与原始时间而非 token 序号完全一致，否则跨模态对齐会被破坏。

## 6. 关键设计取舍与常见误区

第一，TMRoPE 不是简单把三个位置“相加”，而是用不同的位置坐标去驱动同一组频率对，再对 $Q/K$ 做旋转；轴分配（4 个 time、2 个 height、2 个 width）是设计选择，影响各轴分辨率和相对位置表达。第二，音频和视频帧共享时间 $t$，是因为它们描述同一物理时刻；如果音频帧率与视频帧率不同，需要插值/对齐或在 token 序列中细化时间单位。第三，文本 token 的 $t$ 是位置索引，视频 patch 的 $t$ 与 $h/w$ 组合出时空位置；同一个 $t$ 内的多个 token（如 16 个 patch）不是同时发生的不同事件，而是同一帧的空间分解。第四，流式 vs 离线：离线的双向注意力可以看完整输入，流式需要分块和因果/缓存，延迟、吞吐与上下文长度要权衡；语音输出还要考虑首包延迟、语音 token 长度、语速和韵律。第五，Thinker/Talker 解耦的收益是文本推理和语音生成可以分别优化、并行；代价是两者之间需要表示/时间对齐，系统复杂度高。第六，不能把“Omni”理解为任意模态都能生成：本课/官方能力边界应以 README 和论文为准，理解与生成的每个模态要分别确认。第七，位置检查不能只看 shape：`monotonic=True` 和 `audio_video_aligned=True` 才是时间语义的核心验证；如果 $t$ 从 0 到 16 但不单调，或音频/视频 $t$ 不一致，注意力会失去时间对齐。第八，本课的伪音频由图像灰度池化而来、伪视频由平移生成，模型和训练都是 toy，不能据此评价官方 Qwen2.5-Omni 的语音、视频或对话性能。

## 7. 与本课机制实验的对应

`TMRoPE` 实现时间/高/宽三轴 RoPE；`RoPEBlock` 把 RoPE 注入 Q/K；`MiniQwen25Omni` 实现 frame encoder、audio encoder、modality embedding、交错拼接和分类头。`impl/results.md` 的核对点：序列 `seq_len=81`，时间 `time_range=(0,16)`、`time_values=17`，`monotonic=True`、`audio_video_aligned=True`、`patch_grid=4x4`；模型 86,154 参数；8 个 epoch 后 `test_acc=0.3633`。这些验证了：文本 13 + 4$\times$(1 音频 + 16 视频)=81；时间坐标在整条序列非递减；音频帧 $f$ 与视频帧 $f$ 的 16 个 patch 共享同一个时间坐标；3D RoPE 的频率轴分配是 $4t+2h+2w$。与官方实现的差异见 `impl/README.md`：本课没有真实音频、没有 Thinker/Talker、没有语音生成和流式调度，伪音频来自图像灰度池化、伪视频来自位移；主要验证对象是 TMRoPE 的位置语义，而不是官方模型的生成质量。

## 8. 自测与论文阅读提示

合上讲义回答 README 的五个问题：Thinker 和 Talker 各自负责什么；TMRoPE 如何把音频、视频和文本的时间位置统一起来；流式语音为什么需要 token 级延迟控制；音频和视觉编码器特征如何对齐到文本空间；Omni 模型在训练数据和推理调度上比纯 VLM 多了什么。阅读《Qwen2.5-Omni Technical Report》（arXiv:2503.20215），重点看 Thinker-Talker 的输入输出、TMRoPE 的坐标分配、音频/视频 encoder 和流式语音生成；可以再读 Qwen2-VL 的 M-RoPE 设计，理解从 (h,w) 到 (t,h,w) 的扩展动机。自测时请能画出 81 个 token 中哪些位置共享同一 t，解释为什么同一时间内的视频 patch 不应被视为时间递增序列，并思考：如果音频帧率是视频帧率的两倍，应如何设计时间坐标或帧对齐策略。

## 原始论文

- **标题**：Qwen2.5-Omni Technical Report
- **作者**：Jin Xu, Zhifang Guo, Jinzheng He, Hangrui Hu, Ting He, Shuai Bai 等（Qwen Team）
- **发表**：arXiv 2025 / 技术报告（2025）
- **arXiv**：[abs/2503.20215](https://arxiv.org/abs/2503.20215)
- **PDF**：[arxiv.org/pdf/2503.20215](https://arxiv.org/pdf/2503.20215)

## 官方资源

- [官方代码（QwenLM/Qwen2.5-Omni）](https://github.com/QwenLM/Qwen2.5-Omni)
- [官方权重（Qwen2.5-Omni-3B）](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)

## 学习仓库与补充资料

- [Qwen2.5-Omni 官方仓库](https://github.com/QwenLM/Qwen2.5-Omni)
- [Qwen2.5-Omni-3B 模型卡](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)

## 读完要能回答

1. Thinker 和 Talker 各自负责什么？
2. TMRoPE 如何把音频、视频和文本的时间位置统一起来？
3. 流式语音生成为什么要求 token 级延迟控制？
4. 音频编码器和视觉编码器的特征如何对齐到文本空间？
5. Omni 模型在训练数据和推理调度上比纯 VLM 多了什么？

## 机制实验（本地可跑）

实现 TMRoPE 的最小位置编码：给文本、音频帧和视频帧分别生成时间索引，拼接后检查位置编码随时间的单调性与对齐关系。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：30 · 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer](../30-audio-language-models/README.md) · [下一站：32 · 视频时序建模：Tubelet、时空 Attention、VideoMAE →](../../03-video/32-video-temporal-modeling/README.md)
