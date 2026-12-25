# 课程总览

共 75 个主题：**25 门必修**、**27 门选修**、**23 门案例库**。

## 怎么读

1. **先诊断**：先完成第 01 课（基础诊断）。诊断通过就直接进入第 02 课；不通过先按 [foundations.md](../docs/foundations.md) 补最短路径，不要开始背模型名。
2. **再走主线**：按第 02–22 课顺序走完必修主线（LLM 基础 → 视觉与跨模态基础 → VLM 架构与训练 → 数据、评测与对齐）。每门课先读课程 README 的“知识点与原理讲解”和“原始论文详解”，再做机制实验。
3. **最后选方向**：第 26–52 课是选修方向（G 生成、A 音频、V 视频、R 检索与文档、E 3D/具身/Agent、T 推理、S 系统与部署、D 领域与多语言、P 综合项目）。完成主线后，先选 1-2 个方向；不要同时开始全部方向。
4. **案例库按需读**：第 53–75 课是模型家族与专题，不是必修清单，也没有进度要求。面试前按目标岗位挑 2-3 篇精读。
5. **评测基准默认不单独建课**：MMMU、MathVista、HallusionBench、MMBench、POPE 的统一入口仍见 [`docs/benchmarks.md`](../docs/benchmarks.md)，实验部分归入第 23 课（多模态评测）。

每门课的完成标准不是“看过”，而是：能讲清论文、跑通机制实验、做一次真实任务并留下指标/失败分析。

## 阶段路线

| 阶段 | 性质 | 数量 | 目标 |
|---|---|---|---|
| P0 · 基础诊断 | 必修 | 1 | 入学门禁：确认数学、PyTorch、训练和评测没有硬缺口；诊断通过可跳到 L。 |
| L · LLM 基础 | 必修 | 6 | 语言侧从 attention 到位置编码、优化器、分布式训练和推理效率，全部是 VLM 的前置。 |
| M1 · 视觉与跨模态基础 | 必修 | 9 | 视觉自监督、稠密视觉任务、对比对齐、融合结构，以及 BLIP 到 Flamingo 的连接路线。 |
| M2 · VLM 架构与训练 | 必修 | 5 | 从视觉指令微调到设计空间、数据配方和多任务 VLM。 |
| M3 · 数据、评测、对齐与安全 | 必修 | 4 | 能把模型做出来，也能证明它变好、变得可靠：数据过滤、评测协议、偏好对齐与安全可解释性。 |
| G · 生成模型（选修） | 选修 | 7 | 扩散、可控图像编辑、VQ/自回归、flow matching/DiT 与统一理解生成。 |
| A · 音频与语音（选修） | 选修 | 4 | 语音识别、TTS/音频生成、音频-语言模型与全模态语音对话。 |
| V · 视频（选修） | 选修 | 4 | 视频时序建模、视频生成/世界模型、长视频 token 压缩与视频 VLM。 |
| R · 检索与文档（选修） | 选修 | 3 | 检索/RAG、late interaction 与 OCR/文档理解。 |
| E · 3D、具身与 Agent（选修） | 选修 | 5 | 3D 视觉与生成、VLA、GUI Agent 和多模态工具调用，靠近真实世界的路线。 |
| T · 多模态推理（选修） | 选修 | 1 | 视觉搜索、CoT、自洽投票与测试时扩展。 |
| S · 系统与部署（选修） | 选修 | 1 | VLM 服务、KV cache、continuous batching、视觉 token 预算与部署评测。 |
| D · 领域与多语言（选修） | 选修 | 1 | 垂直领域适配、跨语言迁移、领域数据和评测。 |
| P · 综合项目（选修） | 选修 | 1 | 把数据、模型、训练、评测和部署串成可复现的端到端项目。 |
| C · 模型家族与专题案例库 | 案例库 | 23 | 宽覆盖的参考案例：按需要读，不要求逐篇精读，也不进入必做进度。 |

## 课程地图

### P0 · 基础诊断

入学门禁：确认数学、PyTorch、训练和评测没有硬缺口；诊断通过可跳到 L。

- [`01 · 基础诊断（数学·PyTorch·评测）`](required/01-basic-diagnostics/01-p0-diagnostic/README.md) — The Matrix Calculus You Need For Deep Learning

### L · LLM 基础

语言侧从 attention 到位置编码、优化器、分布式训练和推理效率，全部是 VLM 的前置。

- [`02 · Transformer`](required/02-llm-basics/02-transformer/README.md) — Attention Is All You Need
- [`03 · LLM 组件：Tokenizer、归一化、激活与解码`](required/02-llm-basics/03-llm-foundations/README.md) — LLaMA: Open and Efficient Foundation Language Models
- [`04 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE`](required/02-llm-basics/04-llm-position-encoding/README.md) — RoFormer: Enhanced Transformer with Rotary Position Embedding
- [`05 · 优化器、学习率与训练工程`](required/02-llm-basics/05-llm-training-optimizers/README.md) — Decoupled Weight Decay Regularization
- [`06 · 分布式训练与大规模系统`](required/02-llm-basics/06-distributed-training/README.md) — ZeRO: Memory Optimizations Toward Training Trillion Parameter Models
- [`07 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE`](required/02-llm-basics/07-llm-inference-efficiency/README.md) — Fast Transformer Decoding: One Write-Head is All You Need

### M1 · 视觉与跨模态基础

视觉自监督、稠密视觉任务、对比对齐、融合结构，以及 BLIP 到 Flamingo 的连接路线。

- [`08 · ViT`](required/03-vision-multimodal/08-vit/README.md) — An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
- [`09 · 视觉自监督：对比学习与掩码建模`](required/03-vision-multimodal/09-self-supervised-vision/README.md) — A Simple Framework for Contrastive Learning of Visual Representations
- [`10 · 视觉稠密任务：目标检测、分割、深度/姿态/光流`](required/03-vision-multimodal/10-dense-vision/README.md) — End-to-End Object Detection with Transformers
- [`11 · CLIP`](required/03-vision-multimodal/11-clip/README.md) — Learning Transferable Visual Models From Natural Language Supervision
- [`12 · SigLIP`](required/03-vision-multimodal/12-siglip/README.md) — Sigmoid Loss for Language Image Pre-Training
- [`13 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck`](required/03-vision-multimodal/13-multimodal-fusion/README.md) — Perceiver: General Perception with Iterative Attention
- [`14 · BLIP`](required/03-vision-multimodal/14-blip/README.md) — BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation
- [`15 · BLIP-2`](required/03-vision-multimodal/15-blip-2/README.md) — BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models
- [`16 · Flamingo`](required/03-vision-multimodal/16-flamingo/README.md) — Flamingo: a Visual Language Model for Few-Shot Learning

### M2 · VLM 架构与训练

从视觉指令微调到设计空间、数据配方和多任务 VLM。

- [`17 · LLaVA`](required/04-vlm-training/17-llava/README.md) — Visual Instruction Tuning
- [`18 · LLaVA-1.5`](required/04-vlm-training/18-llava-1.5/README.md) — Improved Baselines with Visual Instruction Tuning
- [`19 · Prismatic VLMs`](required/04-vlm-training/19-prismatic-vlms/README.md) — Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models
- [`20 · What Matters When Building VLMs`](required/04-vlm-training/20-what-matters-vlm/README.md) — What matters when building vision-language models?
- [`21 · LLaVA-OneVision`](required/04-vlm-training/21-llava-onevision/README.md) — LLaVA-OneVision: Easy Visual Task Transfer

### M3 · 数据、评测、对齐与安全

能把模型做出来，也能证明它变好、变得可靠：数据过滤、评测协议、偏好对齐与安全可解释性。

- [`22 · 多模态数据工程：过滤、去重、配比与许可`](required/05-data-eval-align-safety/22-multimodal-data/README.md) — DataComp: In search of the next generation of multimodal datasets
- [`23 · 多模态评测：指标、分层、异常样本与置信区间`](required/05-data-eval-align-safety/23-multimodal-evaluation/README.md) — MMBench: Is Your Multi-modal Model an All-around Player?
- [`24 · 多模态对齐与偏好优化：RLHF、DPO、GRPO`](required/05-data-eval-align-safety/24-multimodal-alignment/README.md) — Direct Preference Optimization: Your Language Model is Secretly a Reward Model
- [`25 · 安全、可靠性与可解释性`](required/05-data-eval-align-safety/25-safety-reliability/README.md) — Evaluating Object Hallucination in Large Vision-Language Models

### G · 生成模型（选修）

扩散、可控图像编辑、VQ/自回归、flow matching/DiT 与统一理解生成。

- [`26 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance`](electives/01-generation/26-diffusion-models/README.md) — Denoising Diffusion Probabilistic Models
- [`27 · 图像编辑与可控生成`](electives/01-generation/27-image-editing/README.md) — Adding Conditional Control to Text-to-Image Diffusion Models
- [`28 · VQ-VAE、离散 token 与自回归视觉生成`](electives/01-generation/28-vq-autoregressive-generation/README.md) — Neural Discrete Representation Learning
- [`29 · Flow Matching、Rectified Flow 与 DiT`](electives/01-generation/29-flow-matching-dit/README.md) — Flow Matching for Generative Modeling
- [`30 · Florence-2`](electives/01-generation/30-florence-2/README.md) — Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks
- [`31 · Show-o`](electives/01-generation/31-show-o/README.md) — Show-o: One Single Transformer to Unify Multimodal Understanding and Generation
- [`32 · Janus`](electives/01-generation/32-janus/README.md) — Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation

### A · 音频与语音（选修）

语音识别、TTS/音频生成、音频-语言模型与全模态语音对话。

- [`33 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec`](electives/02-audio/33-speech-recognition/README.md) — Robust Speech Recognition via Large-Scale Weak Supervision
- [`34 · TTS、语音合成与音频生成`](electives/02-audio/34-speech-audio-generation/README.md) — Tacotron: Towards End-to-End Speech Synthesis
- [`35 · 音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer`](electives/02-audio/35-audio-language-models/README.md) — Qwen2-Audio Technical Report
- [`36 · Qwen2.5-Omni`](electives/02-audio/36-qwen2.5-omni/README.md) — Qwen2.5-Omni Technical Report

### V · 视频（选修）

视频时序建模、视频生成/世界模型、长视频 token 压缩与视频 VLM。

- [`37 · 视频时序建模：Tubelet、时空 Attention、VideoMAE`](electives/03-video/37-video-temporal-modeling/README.md) — VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training
- [`38 · 视频生成与世界模型`](electives/03-video/38-video-generation/README.md) — Video Diffusion Models
- [`39 · Video-LLaVA`](electives/03-video/39-video-llava/README.md) — Video-LLaVA: Learning United Visual Representation by Alignment Before Projection
- [`40 · 长视频理解：视觉 token 压缩、时间定位与长上下文`](electives/03-video/40-long-video-understanding/README.md) — LongVILA: Scaling Long-Context Visual Language Models for Long Videos

### R · 检索与文档（选修）

检索/RAG、late interaction 与 OCR/文档理解。

- [`41 · 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用`](electives/04-retrieval-doc/41-multimodal-retrieval/README.md) — Dense Passage Retrieval for Open-Domain Question Answering
- [`42 · ColPali`](electives/04-retrieval-doc/42-colpali/README.md) — ColPali: Efficient Document Retrieval with Vision Language Models
- [`43 · OCR 与文档理解：OCR-free、版面与结构化输出`](electives/04-retrieval-doc/43-ocr-document-understanding/README.md) — OCR-free Document Understanding Transformer

### E · 3D、具身与 Agent（选修）

3D 视觉与生成、VLA、GUI Agent 和多模态工具调用，靠近真实世界的路线。

- [`44 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM`](electives/05-3d-embodied-agent/44-3d-vision/README.md) — NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis
- [`45 · 3D 生成与具身仿真`](electives/05-3d-embodied-agent/45-3d-generation-sim/README.md) — DreamFusion: Text-to-3D using 2D Diffusion
- [`46 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy`](electives/05-3d-embodied-agent/46-embodied-vla/README.md) — OpenVLA: An Open-Source Vision-Language-Action Model
- [`47 · GUI Agent：屏幕理解、GUI Grounding 与长程操作`](electives/05-3d-embodied-agent/47-gui-agent/README.md) — OS-Atlas: A Foundation Action Model for Generalist GUI Agents
- [`48 · 多模态 Agent 与工具调用`](electives/05-3d-embodied-agent/48-multimodal-agent/README.md) — VisualWebArena: Evaluating Multimodal Agents on Realistic Visually Grounded Web Tasks

### T · 多模态推理（选修）

视觉搜索、CoT、自洽投票与测试时扩展。

- [`49 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票`](electives/06-reasoning/49-multimodal-reasoning/README.md) — V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs

### S · 系统与部署（选修）

VLM 服务、KV cache、continuous batching、视觉 token 预算与部署评测。

- [`50 · VLM 部署与推理系统`](electives/07-systems/50-vlm-deployment/README.md) — Efficient Memory Management for Large Language Model Serving with PagedAttention

### D · 领域与多语言（选修）

垂直领域适配、跨语言迁移、领域数据和评测。

- [`51 · 领域应用与多语言`](electives/08-domain/51-domain-multilingual/README.md) — PaLI: A Jointly-Scaled Multilingual Language-Image Model

### P · 综合项目（选修）

把数据、模型、训练、评测和部署串成可复现的端到端项目。

- [`52 · Capstone 端到端项目`](electives/09-capstone/52-capstone/README.md) — VILA: On Pre-training for Visual Language Models

### C · 模型家族与专题案例库

宽覆盖的参考案例：按需要读，不要求逐篇精读，也不进入必做进度。

**案例库 · 视觉骨干**

- [`53 · ResNet`](case-library/01-vision-backbones/53-resnet/README.md) — Deep Residual Learning for Image Recognition
- [`54 · Swin Transformer`](case-library/01-vision-backbones/54-swin-transformer/README.md) — Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
**案例库 · VLM 模型家族**

- [`55 · VLM 入门综述`](case-library/02-vlm-families/55-vlm-survey/README.md) — An Introduction to Vision-Language Modeling
- [`56 · Qwen-VL`](case-library/02-vlm-families/56-qwen-vl/README.md) — Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond
- [`57 · Qwen2-VL`](case-library/02-vlm-families/57-qwen2-vl/README.md) — Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution
- [`58 · Qwen2.5-VL`](case-library/02-vlm-families/58-qwen2.5-vl/README.md) — Qwen2.5-VL Technical Report
- [`59 · Qwen3-VL`](case-library/02-vlm-families/59-qwen3-vl/README.md) — Qwen3-VL Technical Report
- [`60 · InternVL`](case-library/02-vlm-families/60-internvl/README.md) — InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks
- [`61 · InternVL 1.5`](case-library/02-vlm-families/61-internvl-1.5/README.md) — How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites
- [`62 · InternVL 2.5`](case-library/02-vlm-families/62-internvl-2.5/README.md) — Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling
- [`63 · InternVL3`](case-library/02-vlm-families/63-internvl3/README.md) — InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models
- [`64 · InternVL 3.5`](case-library/02-vlm-families/64-internvl-3.5/README.md) — InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency
- [`65 · GLM-4.1V / GLM-4.5V`](case-library/02-vlm-families/65-glm-4.1v-4.5v/README.md) — GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
- [`66 · MiniCPM-V`](case-library/02-vlm-families/66-minicpm-v/README.md) — MiniCPM-V: A GPT-4V Level MLLM on Your Phone
- [`67 · MiniCPM-V 4.5`](case-library/02-vlm-families/67-minicpm-v-4.5/README.md) — MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes
- [`68 · DeepSeek-VL`](case-library/02-vlm-families/68-deepseek-vl/README.md) — DeepSeek-VL: Towards Real-World Vision-Language Understanding
- [`69 · PaliGemma`](case-library/02-vlm-families/69-paligemma/README.md) — PaliGemma: A versatile 3B VLM for transfer
- [`70 · Seed1.5-VL`](case-library/02-vlm-families/70-seed1.5-vl/README.md) — Seed1.5-VL Technical Report
- [`71 · Kimi-VL`](case-library/02-vlm-families/71-kimi-vl/README.md) — Kimi-VL Technical Report
**案例库 · 方法与专题**

- [`72 · ImageBind`](case-library/03-methods/72-imagebind/README.md) — ImageBind: One Embedding Space To Bind Them All
- [`73 · InstructBLIP`](case-library/03-methods/73-instructblip/README.md) — InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning
- [`74 · Cambrian-1`](case-library/03-methods/74-cambrian-1/README.md) — Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs
- [`75 · Molmo & PixMo`](case-library/03-methods/75-molmo/README.md) — Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models

## 必做与选修

- 必修主线：第 01–25 课，共 25 门（P0 / L / M1 / M2 / M3）
- 方向选修：第 26–52 课，共 27 门（G 生成、A 音频、V 视频、R 检索与文档、E 3D/具身/Agent、T 推理、S 系统与部署、D 领域与多语言、P 综合项目）
- 案例库：第 53–75 课，共 23 门（按需阅读）

返回 [根目录 README](../README.md) · 查看 [学习进度](../PROGRESS.md)。
