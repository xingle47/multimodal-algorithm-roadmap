# 学习进度

把 `[ ]` 改成 `[x]`。每周更新一次即可；**不要为了勾满而跳过实践，也不要按案例库数量制造焦虑**。

## 怎么看这张表

- **论文**：能回答本课 README 的问题，并写出 5 句总结。
- **原理**：读完本课 `lecture.md` 的知识点与原理讲解，能合上复述核心公式与结构。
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
| [01 · 基础诊断（数学·PyTorch·评测）](courses/required/01-basic-diagnostics/01-p0-diagnostic/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### L · LLM 基础

语言侧从 attention 到位置编码、优化器和推理效率，全部是 VLM 的前置。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [02 · Transformer](courses/required/02-llm-basics/02-transformer/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [03 · LLM 组件：Tokenizer、归一化、激活与解码](courses/required/02-llm-basics/03-llm-foundations/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [04 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE](courses/required/02-llm-basics/04-llm-position-encoding/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [05 · 优化器、学习率与训练工程](courses/required/02-llm-basics/05-llm-training-optimizers/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [06 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE](courses/required/02-llm-basics/06-llm-inference-efficiency/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### M1 · 视觉与跨模态基础

视觉自监督、对比对齐、融合结构，以及 BLIP 到 Flamingo 的连接路线。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [07 · ViT](courses/required/03-vision-multimodal/07-vit/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [08 · 视觉自监督：对比学习与掩码建模](courses/required/03-vision-multimodal/08-self-supervised-vision/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [09 · CLIP](courses/required/03-vision-multimodal/09-clip/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [10 · SigLIP](courses/required/03-vision-multimodal/10-siglip/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [11 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck](courses/required/03-vision-multimodal/11-multimodal-fusion/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [12 · BLIP](courses/required/03-vision-multimodal/12-blip/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [13 · BLIP-2](courses/required/03-vision-multimodal/13-blip-2/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [14 · Flamingo](courses/required/03-vision-multimodal/14-flamingo/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### M2 · VLM 架构与训练

从视觉指令微调到设计空间、数据配方和多任务 VLM。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [15 · LLaVA](courses/required/04-vlm-training/15-llava/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [16 · LLaVA-1.5](courses/required/04-vlm-training/16-llava-1.5/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [17 · Prismatic VLMs](courses/required/04-vlm-training/17-prismatic-vlms/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [18 · What Matters When Building VLMs](courses/required/04-vlm-training/18-what-matters-vlm/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [19 · LLaVA-OneVision](courses/required/04-vlm-training/19-llava-onevision/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### M3 · 数据、评测与对齐

能把模型做出来，也能证明它变好了：数据过滤、评测协议和偏好对齐。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [20 · 多模态数据工程：过滤、去重、配比与许可](courses/required/05-data-eval-align/20-multimodal-data/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [21 · 多模态评测：指标、分层、异常样本与置信区间](courses/required/05-data-eval-align/21-multimodal-evaluation/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [22 · 多模态对齐与偏好优化：RLHF、DPO、GRPO](courses/required/05-data-eval-align/22-multimodal-alignment/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

## 方向选修（至少选一个方向）

选修不需要全做。先选择你的目标方向，完成该方向前两门，再决定是否扩展。

### G · 生成模型（选修）

扩散、VQ/自回归、flow matching/DiT 与统一理解生成。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [23 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance](courses/electives/01-generation/23-diffusion-models/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [24 · VQ-VAE、离散 token 与自回归视觉生成](courses/electives/01-generation/24-vq-autoregressive-generation/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [25 · Flow Matching、Rectified Flow 与 DiT](courses/electives/01-generation/25-flow-matching-dit/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [26 · Florence-2](courses/electives/01-generation/26-florence-2/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [27 · Show-o](courses/electives/01-generation/27-show-o/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [28 · Janus](courses/electives/01-generation/28-janus/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### A · 音频与语音（选修）

语音识别、音频-语言模型与全模态语音对话。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [29 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec](courses/electives/02-audio/29-speech-recognition/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [30 · 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer](courses/electives/02-audio/30-audio-language-models/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [31 · Qwen2.5-Omni](courses/electives/02-audio/31-qwen2.5-omni/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### V · 视频（选修）

视频时序建模、长视频 token 压缩与视频 VLM。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [32 · 视频时序建模：Tubelet、时空 Attention、VideoMAE](courses/electives/03-video/32-video-temporal-modeling/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [33 · Video-LLaVA](courses/electives/03-video/33-video-llava/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [34 · 长视频理解：视觉 token 压缩、时间定位与长上下文](courses/electives/03-video/34-long-video-understanding/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### R · 检索与文档（选修）

检索/RAG、late interaction 与 OCR/文档理解。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [35 · 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用](courses/electives/04-retrieval-doc/35-multimodal-retrieval/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [36 · ColPali](courses/electives/04-retrieval-doc/36-colpali/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [37 · OCR 与文档理解：OCR-free、版面与结构化输出](courses/electives/04-retrieval-doc/37-ocr-document-understanding/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### E · 3D、具身与 Agent（选修）

3D 视觉、VLA 和 GUI Agent 三条靠近真实世界的路线。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [38 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM](courses/electives/05-3d-embodied-agent/38-3d-vision/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [39 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy](courses/electives/05-3d-embodied-agent/39-embodied-vla/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |
| [40 · GUI Agent：屏幕理解、GUI Grounding 与长程操作](courses/electives/05-3d-embodied-agent/40-gui-agent/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

### T · 多模态推理（选修）

视觉搜索、CoT、自洽投票与测试时扩展。

| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |
|---|---|---|---|---|---|
| [41 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票](courses/electives/06-reasoning/41-multimodal-reasoning/README.md) | [ ] | [ ] | [ ] | [ ] | [ ] |

## 案例库（不设进度）

这些是对照和检索入口，不是必须完成的 23 个任务。按岗位选择 2-3 篇精读即可。

- [42 · ResNet](courses/case-library/01-vision-backbones/42-resnet/README.md) — Deep Residual Learning for Image Recognition
- [43 · Swin Transformer](courses/case-library/01-vision-backbones/43-swin-transformer/README.md) — Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
- [44 · VLM 入门综述](courses/case-library/02-vlm-families/44-vlm-survey/README.md) — An Introduction to Vision-Language Modeling
- [45 · Qwen-VL](courses/case-library/02-vlm-families/45-qwen-vl/README.md) — Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond
- [46 · Qwen2-VL](courses/case-library/02-vlm-families/46-qwen2-vl/README.md) — Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution
- [47 · Qwen2.5-VL](courses/case-library/02-vlm-families/47-qwen2.5-vl/README.md) — Qwen2.5-VL Technical Report
- [48 · Qwen3-VL](courses/case-library/02-vlm-families/48-qwen3-vl/README.md) — Qwen3-VL Technical Report
- [49 · InternVL](courses/case-library/02-vlm-families/49-internvl/README.md) — InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks
- [50 · InternVL 1.5](courses/case-library/02-vlm-families/50-internvl-1.5/README.md) — How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites
- [51 · InternVL 2.5](courses/case-library/02-vlm-families/51-internvl-2.5/README.md) — Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling
- [52 · InternVL3](courses/case-library/02-vlm-families/52-internvl3/README.md) — InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models
- [53 · InternVL 3.5](courses/case-library/02-vlm-families/53-internvl-3.5/README.md) — InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency
- [54 · GLM-4.1V / GLM-4.5V](courses/case-library/02-vlm-families/54-glm-4.1v-4.5v/README.md) — GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
- [55 · MiniCPM-V](courses/case-library/02-vlm-families/55-minicpm-v/README.md) — MiniCPM-V: A GPT-4V Level MLLM on Your Phone
- [56 · MiniCPM-V 4.5](courses/case-library/02-vlm-families/56-minicpm-v-4.5/README.md) — MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes
- [57 · DeepSeek-VL](courses/case-library/02-vlm-families/57-deepseek-vl/README.md) — DeepSeek-VL: Towards Real-World Vision-Language Understanding
- [58 · PaliGemma](courses/case-library/02-vlm-families/58-paligemma/README.md) — PaliGemma: A versatile 3B VLM for transfer
- [59 · Seed1.5-VL](courses/case-library/02-vlm-families/59-seed1.5-vl/README.md) — Seed1.5-VL Technical Report
- [60 · Kimi-VL](courses/case-library/02-vlm-families/60-kimi-vl/README.md) — Kimi-VL Technical Report
- [61 · ImageBind](courses/case-library/03-methods/61-imagebind/README.md) — ImageBind: One Embedding Space To Bind Them All
- [62 · InstructBLIP](courses/case-library/03-methods/62-instructblip/README.md) — InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning
- [63 · Cambrian-1](courses/case-library/03-methods/63-cambrian-1/README.md) — Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs
- [64 · Molmo & PixMo](courses/case-library/03-methods/64-molmo/README.md) — Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models
