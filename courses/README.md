# 课程总览

共 64 个主题：**22 门必修**、**19 门选修**、**23 门案例库**。

## 怎么读

1. **先诊断**：先完成 `P0.1`。诊断通过就直接进入 `L`；不通过先补最短路径，不要开始背模型名。
2. **再走主线**：`L → M1 → M2 → M3`。主线按阶段顺序执行，每门课先做机制实验，再做真实任务。
3. **最后选方向**：`G/A/V/R/E/T` 是选修方向。完成主线后，先选 1-2 个方向；不要同时开始全部方向。
4. **案例库按需读**：`C` 中的模型家族不是必修清单，也没有进度要求。面试前按目标岗位挑 2-3 篇精读。
5. **评测基准默认不单独建课**：MMMU、MathVista、HallusionBench、MMBench、POPE 的统一入口仍见 [`docs/benchmarks.md`](../docs/benchmarks.md)，实验部分归入 MM4。

每门课的完成标准不是“看过”，而是：能讲清论文、跑通机制实验、做一次真实任务并留下指标/失败分析。

## 阶段路线

| 阶段 | 性质 | 数量 | 目标 |
|---|---|---|---|
| P0 · 基础诊断 | 必修 | 1 | 入学门禁：确认数学、PyTorch、训练和评测没有硬缺口；诊断通过可跳到 L。 |
| L · LLM 基础 | 必修 | 5 | 语言侧从 attention 到位置编码、优化器和推理效率，全部是 VLM 的前置。 |
| M1 · 视觉与跨模态基础 | 必修 | 8 | 视觉自监督、对比对齐、融合结构，以及 BLIP 到 Flamingo 的连接路线。 |
| M2 · VLM 架构与训练 | 必修 | 5 | 从视觉指令微调到设计空间、数据配方和多任务 VLM。 |
| M3 · 数据、评测与对齐 | 必修 | 3 | 能把模型做出来，也能证明它变好了：数据过滤、评测协议和偏好对齐。 |
| G · 生成模型（选修） | 选修 | 6 | 扩散、VQ/自回归、flow matching/DiT 与统一理解生成。 |
| A · 音频与语音（选修） | 选修 | 3 | 语音识别、音频-语言模型与全模态语音对话。 |
| V · 视频（选修） | 选修 | 3 | 视频时序建模、长视频 token 压缩与视频 VLM。 |
| R · 检索与文档（选修） | 选修 | 3 | 检索/RAG、late interaction 与 OCR/文档理解。 |
| E · 3D、具身与 Agent（选修） | 选修 | 3 | 3D 视觉、VLA 和 GUI Agent 三条靠近真实世界的路线。 |
| T · 多模态推理（选修） | 选修 | 1 | 视觉搜索、CoT、自洽投票与测试时扩展。 |
| C · 模型家族与专题案例库 | 案例库 | 23 | 宽覆盖的参考案例：按需要读，不要求逐篇精读，也不进入必做进度。 |

## 课程地图

### P0 · 基础诊断

入学门禁：确认数学、PyTorch、训练和评测没有硬缺口；诊断通过可跳到 L。

- [`P0.1 · 基础诊断（数学·PyTorch·评测）`](p0-diagnostic/README.md) — The Matrix Calculus You Need For Deep Learning

### L · LLM 基础

语言侧从 attention 到位置编码、优化器和推理效率，全部是 VLM 的前置。

- [`01 · Transformer`](01-transformer/README.md) — Attention Is All You Need
- [`L1 · LLM 组件：Tokenizer、归一化、激活与解码`](llm-foundations/README.md) — LLaMA: Open and Efficient Foundation Language Models
- [`L2 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE`](llm-position-encoding/README.md) — RoFormer: Enhanced Transformer with Rotary Position Embedding
- [`L3 · 优化器、学习率与训练工程`](llm-training-optimizers/README.md) — Decoupled Weight Decay Regularization
- [`L4 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE`](llm-inference-efficiency/README.md) — Fast Transformer Decoding: One Write-Head is All You Need

### M1 · 视觉与跨模态基础

视觉自监督、对比对齐、融合结构，以及 BLIP 到 Flamingo 的连接路线。

- [`03 · ViT`](03-vit/README.md) — An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
- [`MM1 · 视觉自监督：对比学习与掩码建模`](self-supervised-vision/README.md) — A Simple Framework for Contrastive Learning of Visual Representations
- [`05 · CLIP`](05-clip/README.md) — Learning Transferable Visual Models From Natural Language Supervision
- [`28 · SigLIP`](28-siglip/README.md) — Sigmoid Loss for Language Image Pre-Training
- [`MM2 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck`](multimodal-fusion/README.md) — Perceiver: General Perception with Iterative Attention
- [`06 · BLIP`](06-blip/README.md) — BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation
- [`07 · BLIP-2`](07-blip-2/README.md) — BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models
- [`27 · Flamingo`](27-flamingo/README.md) — Flamingo: a Visual Language Model for Few-Shot Learning

### M2 · VLM 架构与训练

从视觉指令微调到设计空间、数据配方和多任务 VLM。

- [`08 · LLaVA`](08-llava/README.md) — Visual Instruction Tuning
- [`09 · LLaVA-1.5`](09-llava-1.5/README.md) — Improved Baselines with Visual Instruction Tuning
- [`31 · Prismatic VLMs`](31-prismatic-vlms/README.md) — Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models
- [`32 · What Matters When Building VLMs`](32-what-matters-vlm/README.md) — What matters when building vision-language models?
- [`34 · LLaVA-OneVision`](34-llava-onevision/README.md) — LLaVA-OneVision: Easy Visual Task Transfer

### M3 · 数据、评测与对齐

能把模型做出来，也能证明它变好了：数据过滤、评测协议和偏好对齐。

- [`MM3 · 多模态数据工程：过滤、去重、配比与许可`](multimodal-data/README.md) — DataComp: In search of the next generation of multimodal datasets
- [`MM4 · 多模态评测：指标、分层、异常样本与置信区间`](multimodal-evaluation/README.md) — MMBench: Is Your Multi-modal Model an All-around Player?
- [`MM5 · 多模态对齐与偏好优化：RLHF、DPO、GRPO`](multimodal-alignment/README.md) — Direct Preference Optimization: Your Language Model is Secretly a Reward Model

### G · 生成模型（选修）

扩散、VQ/自回归、flow matching/DiT 与统一理解生成。

- [`G1 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance`](diffusion-models/README.md) — Denoising Diffusion Probabilistic Models
- [`G2 · VQ-VAE、离散 token 与自回归视觉生成`](vq-autoregressive-generation/README.md) — Neural Discrete Representation Learning
- [`G3 · Flow Matching、Rectified Flow 与 DiT`](flow-matching-dit/README.md) — Flow Matching for Generative Modeling
- [`36 · Florence-2`](36-florence-2/README.md) — Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks
- [`37 · Show-o`](37-show-o/README.md) — Show-o: One Single Transformer to Unify Multimodal Understanding and Generation
- [`38 · Janus`](38-janus/README.md) — Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation

### A · 音频与语音（选修）

语音识别、音频-语言模型与全模态语音对话。

- [`A1 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec`](speech-recognition/README.md) — Robust Speech Recognition via Large-Scale Weak Supervision
- [`A2 · 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer`](audio-language-models/README.md) — Qwen2-Audio Technical Report
- [`39 · Qwen2.5-Omni`](39-qwen2.5-omni/README.md) — Qwen2.5-Omni Technical Report

### V · 视频（选修）

视频时序建模、长视频 token 压缩与视频 VLM。

- [`V1 · 视频时序建模：Tubelet、时空 Attention、VideoMAE`](video-temporal-modeling/README.md) — VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training
- [`41 · Video-LLaVA`](41-video-llava/README.md) — Video-LLaVA: Learning United Visual Representation by Alignment Before Projection
- [`V2 · 长视频理解：视觉 token 压缩、时间定位与长上下文`](long-video-understanding/README.md) — LongVILA: Scaling Long-Context Visual Language Models for Long Videos

### R · 检索与文档（选修）

检索/RAG、late interaction 与 OCR/文档理解。

- [`MM6 · 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用`](multimodal-retrieval/README.md) — Dense Passage Retrieval for Open-Domain Question Answering
- [`40 · ColPali`](40-colpali/README.md) — ColPali: Efficient Document Retrieval with Vision Language Models
- [`MM7 · OCR 与文档理解：OCR-free、版面与结构化输出`](ocr-document-understanding/README.md) — OCR-free Document Understanding Transformer

### E · 3D、具身与 Agent（选修）

3D 视觉、VLA 和 GUI Agent 三条靠近真实世界的路线。

- [`E1 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM`](3d-vision/README.md) — NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis
- [`E2 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy`](embodied-vla/README.md) — OpenVLA: An Open-Source Vision-Language-Action Model
- [`E3 · GUI Agent：屏幕理解、GUI Grounding 与长程操作`](gui-agent/README.md) — OS-Atlas: A Foundation Action Model for Generalist GUI Agents

### T · 多模态推理（选修）

视觉搜索、CoT、自洽投票与测试时扩展。

- [`MM8 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票`](multimodal-reasoning/README.md) — V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs

### C · 模型家族与专题案例库

宽覆盖的参考案例：按需要读，不要求逐篇精读，也不进入必做进度。

- [`02 · ResNet`](02-resnet/README.md) — Deep Residual Learning for Image Recognition
- [`04 · Swin Transformer`](04-swin-transformer/README.md) — Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
- [`10 · VLM 入门综述`](10-vlm-survey/README.md) — An Introduction to Vision-Language Modeling
- [`11 · Qwen-VL`](11-qwen-vl/README.md) — Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond
- [`12 · Qwen2-VL`](12-qwen2-vl/README.md) — Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution
- [`13 · Qwen2.5-VL`](13-qwen2.5-vl/README.md) — Qwen2.5-VL Technical Report
- [`14 · Qwen3-VL`](14-qwen3-vl/README.md) — Qwen3-VL Technical Report
- [`15 · InternVL`](15-internvl/README.md) — InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks
- [`16 · InternVL 1.5`](16-internvl-1.5/README.md) — How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites
- [`17 · InternVL 2.5`](17-internvl-2.5/README.md) — Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling
- [`18 · InternVL3`](18-internvl3/README.md) — InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models
- [`19 · InternVL 3.5`](19-internvl-3.5/README.md) — InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency
- [`20 · GLM-4.1V / GLM-4.5V`](20-glm-4.1v-4.5v/README.md) — GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
- [`21 · MiniCPM-V`](21-minicpm-v/README.md) — MiniCPM-V: A GPT-4V Level MLLM on Your Phone
- [`22 · MiniCPM-V 4.5`](22-minicpm-v-4.5/README.md) — MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes
- [`23 · DeepSeek-VL`](23-deepseek-vl/README.md) — DeepSeek-VL: Towards Real-World Vision-Language Understanding
- [`24 · PaliGemma`](24-paligemma/README.md) — PaliGemma: A versatile 3B VLM for transfer
- [`25 · Seed1.5-VL`](25-seed1.5-vl/README.md) — Seed1.5-VL Technical Report
- [`26 · Kimi-VL`](26-kimi-vl/README.md) — Kimi-VL Technical Report
- [`29 · ImageBind`](29-imagebind/README.md) — ImageBind: One Embedding Space To Bind Them All
- [`30 · InstructBLIP`](30-instructblip/README.md) — InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning
- [`33 · Cambrian-1`](33-cambrian-1/README.md) — Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs
- [`35 · Molmo & PixMo`](35-molmo/README.md) — Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models

## 必做与选修

- 必修主线：22 门（P0 / L / M1 / M2 / M3）
- 方向选修：19 门（G 生成、A 音频、V 视频、R 检索与文档、E 3D/具身/Agent、T 推理）
- 案例库：23 门（C，按需阅读）

返回 [根目录 README](../README.md) · 查看 [学习进度](../PROGRESS.md)。
