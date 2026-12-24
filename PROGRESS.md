# 学习进度

把 `[ ]` 改成 `[x]`。每周更新一次即可；**不要为了勾满而跳过实践，也不要按案例库数量制造焦虑**。

## 怎么看这张表

- **论文**：能回答本课 README 的问题，并写出 5 句总结。
- **机制实现**：跑通本课 `impl` 或诊断，且能解释关键张量和公式。
- **真实实验**：完成 `real_practice` 中的数据/模型/评测闭环，留下命令、日志和指标。
- **消融/失败分析**：至少改变一个变量做对照，保存一个失败样例。
- **笔记**：链接到 `notes.md` 或一个外部报告。

当前共 64 门：必修 22、选修 19、案例库 23。必修完成后再进入选修；案例库不设进度。

## 必修主线

### P0 · 基础诊断

入学门禁：确认数学、PyTorch、训练和评测没有硬缺口；诊断通过可跳到 L。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [P0.1 · 基础诊断（数学·PyTorch·评测）](courses/p0-diagnostic/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### L · LLM 基础

语言侧从 attention 到位置编码、优化器和推理效率，全部是 VLM 的前置。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [01 · Transformer](courses/01-transformer/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [L1 · LLM 组件：Tokenizer、归一化、激活与解码](courses/llm-foundations/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [L2 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE](courses/llm-position-encoding/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [L3 · 优化器、学习率与训练工程](courses/llm-training-optimizers/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [L4 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE](courses/llm-inference-efficiency/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### M1 · 视觉与跨模态基础

视觉自监督、对比对齐、融合结构，以及 BLIP 到 Flamingo 的连接路线。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [03 · ViT](courses/03-vit/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [MM1 · 视觉自监督：对比学习与掩码建模](courses/self-supervised-vision/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [05 · CLIP](courses/05-clip/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [28 · SigLIP](courses/28-siglip/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [MM2 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck](courses/multimodal-fusion/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [06 · BLIP](courses/06-blip/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [07 · BLIP-2](courses/07-blip-2/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [27 · Flamingo](courses/27-flamingo/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### M2 · VLM 架构与训练

从视觉指令微调到设计空间、数据配方和多任务 VLM。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [08 · LLaVA](courses/08-llava/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [09 · LLaVA-1.5](courses/09-llava-1.5/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [31 · Prismatic VLMs](courses/31-prismatic-vlms/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [32 · What Matters When Building VLMs](courses/32-what-matters-vlm/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [34 · LLaVA-OneVision](courses/34-llava-onevision/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### M3 · 数据、评测与对齐

能把模型做出来，也能证明它变好了：数据过滤、评测协议和偏好对齐。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [MM3 · 多模态数据工程：过滤、去重、配比与许可](courses/multimodal-data/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [MM4 · 多模态评测：指标、分层、异常样本与置信区间](courses/multimodal-evaluation/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [MM5 · 多模态对齐与偏好优化：RLHF、DPO、GRPO](courses/multimodal-alignment/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

## 方向选修（至少选一个方向）

选修不需要全做。先选择你的目标方向，完成该方向前两门，再决定是否扩展。

### G · 生成模型（选修）

扩散、VQ/自回归、flow matching/DiT 与统一理解生成。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [G1 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance](courses/diffusion-models/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [G2 · VQ-VAE、离散 token 与自回归视觉生成](courses/vq-autoregressive-generation/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [G3 · Flow Matching、Rectified Flow 与 DiT](courses/flow-matching-dit/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [36 · Florence-2](courses/36-florence-2/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [37 · Show-o](courses/37-show-o/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [38 · Janus](courses/38-janus/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### A · 音频与语音（选修）

语音识别、音频-语言模型与全模态语音对话。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [A1 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec](courses/speech-recognition/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [A2 · 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer](courses/audio-language-models/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [39 · Qwen2.5-Omni](courses/39-qwen2.5-omni/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### V · 视频（选修）

视频时序建模、长视频 token 压缩与视频 VLM。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [V1 · 视频时序建模：Tubelet、时空 Attention、VideoMAE](courses/video-temporal-modeling/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [V2 · 长视频理解：视觉 token 压缩、时间定位与长上下文](courses/long-video-understanding/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [41 · Video-LLaVA](courses/41-video-llava/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### R · 检索与文档（选修）

检索/RAG、late interaction 与 OCR/文档理解。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [MM6 · 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用](courses/multimodal-retrieval/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [40 · ColPali](courses/40-colpali/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [MM7 · OCR 与文档理解：OCR-free、版面与结构化输出](courses/ocr-document-understanding/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### E · 3D、具身与 Agent（选修）

3D 视觉、VLA 和 GUI Agent 三条靠近真实世界的路线。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [E1 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM](courses/3d-vision/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [E2 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy](courses/embodied-vla/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [E3 · GUI Agent：屏幕理解、GUI Grounding 与长程操作](courses/gui-agent/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### T · 多模态推理（选修）

视觉搜索、CoT、自洽投票与测试时扩展。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [MM8 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票](courses/multimodal-reasoning/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

## 案例库（不设进度）

这些是对照和检索入口，不是必须完成的 23 个任务。按岗位选择 2-3 篇精读即可。

- [02 · ResNet](courses/02-resnet/README.md) — Deep Residual Learning for Image Recognition
- [04 · Swin Transformer](courses/04-swin-transformer/README.md) — Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
- [10 · VLM 入门综述](courses/10-vlm-survey/README.md) — An Introduction to Vision-Language Modeling
- [11 · Qwen-VL](courses/11-qwen-vl/README.md) — Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond
- [12 · Qwen2-VL](courses/12-qwen2-vl/README.md) — Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution
- [13 · Qwen2.5-VL](courses/13-qwen2.5-vl/README.md) — Qwen2.5-VL Technical Report
- [14 · Qwen3-VL](courses/14-qwen3-vl/README.md) — Qwen3-VL Technical Report
- [15 · InternVL](courses/15-internvl/README.md) — InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks
- [16 · InternVL 1.5](courses/16-internvl-1.5/README.md) — How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites
- [17 · InternVL 2.5](courses/17-internvl-2.5/README.md) — Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling
- [18 · InternVL3](courses/18-internvl3/README.md) — InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models
- [19 · InternVL 3.5](courses/19-internvl-3.5/README.md) — InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency
- [20 · GLM-4.1V / GLM-4.5V](courses/20-glm-4.1v-4.5v/README.md) — GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
- [21 · MiniCPM-V](courses/21-minicpm-v/README.md) — MiniCPM-V: A GPT-4V Level MLLM on Your Phone
- [22 · MiniCPM-V 4.5](courses/22-minicpm-v-4.5/README.md) — MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes
- [23 · DeepSeek-VL](courses/23-deepseek-vl/README.md) — DeepSeek-VL: Towards Real-World Vision-Language Understanding
- [24 · PaliGemma](courses/24-paligemma/README.md) — PaliGemma: A versatile 3B VLM for transfer
- [25 · Seed1.5-VL](courses/25-seed1.5-vl/README.md) — Seed1.5-VL Technical Report
- [26 · Kimi-VL](courses/26-kimi-vl/README.md) — Kimi-VL Technical Report
- [29 · ImageBind](courses/29-imagebind/README.md) — ImageBind: One Embedding Space To Bind Them All
- [30 · InstructBLIP](courses/30-instructblip/README.md) — InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning
- [33 · Cambrian-1](courses/33-cambrian-1/README.md) — Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs
- [35 · Molmo & PixMo](courses/35-molmo/README.md) — Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models
