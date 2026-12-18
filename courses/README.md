# 课程总览

共 41 个主题。P0 已跳过，从 P1 开始。

## 怎么读

1. **主线**：`01 Transformer → 02 ResNet → 03 ViT → 05 CLIP → 08 LLaVA → 09 LLaVA-1.5 → 10 VLM 综述`。
2. **交叉补充**：`04 Swin`、`06 BLIP`、`07 BLIP-2`，按需要插在主线的相应位置。
3. **模型家族**：`11-26` 是扩展阅读。每个家族先读 2-3 篇，其余泛读摘要、架构图和实验表，不要线性逐篇精读。
4. **P2 进阶**：`27-41` 是顶会/预印本进阶论文。先读设计空间与训练配方（Prismatic、What matters、Cambrian-1），再读统一/全模态（Show-o、Janus、Qwen2.5-Omni）、检索（ColPali）和视频（Video-LLaVA）。
5. **评测基准**：MMMU、MathVista、HallusionBench、MMBench、POPE 不单独建模型目录，统一见 `docs/benchmarks.md`。

每篇读完都要回答 README 里的问题，并完成 5090 任务。不要只做“读过”的标记。

## 全部课程

| # | 主题 | 原始论文 | 阶段 | 课程 |
|---:|---|---|---|---|
| 1 | Transformer | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | P1 · 基础 | [README](01-transformer/README.md) |
| 2 | ResNet | [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) | P1 · 基础 | [README](02-resnet/README.md) |
| 3 | ViT | [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929) | P1 · 基础 | [README](03-vit/README.md) |
| 4 | Swin Transformer | [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030) | P1 · 基础 | [README](04-swin-transformer/README.md) |
| 5 | CLIP | [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) | P1 · 跨模态基础 | [README](05-clip/README.md) |
| 6 | BLIP | [BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation](https://arxiv.org/abs/2201.12086) | P1 · 跨模态基础 | [README](06-blip/README.md) |
| 7 | BLIP-2 | [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://arxiv.org/abs/2301.12597) | P1 · 跨模态基础 | [README](07-blip-2/README.md) |
| 8 | LLaVA | [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) | P1 · VLM 入门 | [README](08-llava/README.md) |
| 9 | LLaVA-1.5 | [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) | P1 · VLM 入门 | [README](09-llava-1.5/README.md) |
| 10 | VLM 入门综述 | [An Introduction to Vision-Language Modeling](https://arxiv.org/abs/2405.17247) | P1 · VLM 入门 | [README](10-vlm-survey/README.md) |
| 11 | Qwen-VL | [Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond](https://arxiv.org/abs/2308.12966) | P1 · VLM 家族（扩展阅读） | [README](11-qwen-vl/README.md) |
| 12 | Qwen2-VL | [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191) | P1 · VLM 家族（扩展阅读） | [README](12-qwen2-vl/README.md) |
| 13 | Qwen2.5-VL | [Qwen2.5-VL Technical Report](https://arxiv.org/abs/2502.13923) | P1 · VLM 家族（扩展阅读） | [README](13-qwen2.5-vl/README.md) |
| 14 | Qwen3-VL | [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631) | P1 · VLM 家族（扩展阅读） | [README](14-qwen3-vl/README.md) |
| 15 | InternVL | [InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks](https://arxiv.org/abs/2312.14238) | P1 · VLM 家族（扩展阅读） | [README](15-internvl/README.md) |
| 16 | InternVL 1.5 | [How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites](https://arxiv.org/abs/2404.16821) | P1 · VLM 家族（扩展阅读） | [README](16-internvl-1.5/README.md) |
| 17 | InternVL 2.5 | [Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling](https://arxiv.org/abs/2412.05271) | P1 · VLM 家族（扩展阅读） | [README](17-internvl-2.5/README.md) |
| 18 | InternVL3 | [InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models](https://arxiv.org/abs/2504.10479) | P1 · VLM 家族（扩展阅读） | [README](18-internvl3/README.md) |
| 19 | InternVL 3.5 | [InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency](https://arxiv.org/abs/2508.18265) | P1 · VLM 家族（扩展阅读） | [README](19-internvl-3.5/README.md) |
| 20 | GLM-4.1V / GLM-4.5V | [GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning](https://arxiv.org/abs/2507.01006) | P1 · VLM 家族（扩展阅读） | [README](20-glm-4.1v-4.5v/README.md) |
| 21 | MiniCPM-V | [MiniCPM-V: A GPT-4V Level MLLM on Your Phone](https://arxiv.org/abs/2408.01800) | P1 · VLM 家族（扩展阅读） | [README](21-minicpm-v/README.md) |
| 22 | MiniCPM-V 4.5 | [MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes](https://arxiv.org/abs/2509.18154) | P1 · VLM 家族（扩展阅读） | [README](22-minicpm-v-4.5/README.md) |
| 23 | DeepSeek-VL | [DeepSeek-VL: Towards Real-World Vision-Language Understanding](https://arxiv.org/abs/2403.05525) | P1 · VLM 家族（扩展阅读） | [README](23-deepseek-vl/README.md) |
| 24 | PaliGemma | [PaliGemma: A versatile 3B VLM for transfer](https://arxiv.org/abs/2407.07726) | P1 · VLM 家族（扩展阅读） | [README](24-paligemma/README.md) |
| 25 | Seed1.5-VL | [Seed1.5-VL Technical Report](https://arxiv.org/abs/2505.07062) | P1 · VLM 家族（扩展阅读） | [README](25-seed1.5-vl/README.md) |
| 26 | Kimi-VL | [Kimi-VL Technical Report](https://arxiv.org/abs/2504.07491) | P1 · VLM 家族（扩展阅读） | [README](26-kimi-vl/README.md) |
| 27 | Flamingo | [Flamingo: a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198) | P2 · 架构与对齐 | [README](27-flamingo/README.md) |
| 28 | SigLIP | [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343) | P2 · 架构与对齐 | [README](28-siglip/README.md) |
| 29 | ImageBind | [ImageBind: One Embedding Space To Bind Them All](https://arxiv.org/abs/2305.05665) | P2 · 架构与对齐 | [README](29-imagebind/README.md) |
| 30 | InstructBLIP | [InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning](https://arxiv.org/abs/2305.06500) | P2 · 架构与对齐 | [README](30-instructblip/README.md) |
| 31 | Prismatic VLMs | [Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models](https://arxiv.org/abs/2402.07865) | P2 · 设计与训练配方 | [README](31-prismatic-vlms/README.md) |
| 32 | What Matters When Building VLMs | [What matters when building vision-language models?](https://arxiv.org/abs/2405.02246) | P2 · 设计与训练配方 | [README](32-what-matters-vlm/README.md) |
| 33 | Cambrian-1 | [Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs](https://arxiv.org/abs/2406.16860) | P2 · 设计与训练配方 | [README](33-cambrian-1/README.md) |
| 34 | LLaVA-OneVision | [LLaVA-OneVision: Easy Visual Task Transfer](https://arxiv.org/abs/2408.03326) | P2 · 设计与训练配方 | [README](34-llava-onevision/README.md) |
| 35 | Molmo & PixMo | [Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models](https://arxiv.org/abs/2409.17146) | P2 · 设计与训练配方 | [README](35-molmo/README.md) |
| 36 | Florence-2 | [Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks](https://arxiv.org/abs/2311.06242) | P2 · 统一与全模态 | [README](36-florence-2/README.md) |
| 37 | Show-o | [Show-o: One Single Transformer to Unify Multimodal Understanding and Generation](https://arxiv.org/abs/2408.12528) | P2 · 统一与全模态 | [README](37-show-o/README.md) |
| 38 | Janus | [Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation](https://arxiv.org/abs/2410.13848) | P2 · 统一与全模态 | [README](38-janus/README.md) |
| 39 | Qwen2.5-Omni | [Qwen2.5-Omni Technical Report](https://arxiv.org/abs/2503.20215) | P2 · 统一与全模态 | [README](39-qwen2.5-omni/README.md) |
| 40 | ColPali | [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449) | P2 · 检索与视频 | [README](40-colpali/README.md) |
| 41 | Video-LLaVA | [Video-LLaVA: Learning United Visual Representation by Alignment Before Projection](https://arxiv.org/abs/2311.10122) | P2 · 检索与视频 | [README](41-video-llava/README.md) |

## 学习阶段

### P1 · 基础

[Transformer](01-transformer/README.md)、[ResNet](02-resnet/README.md)、[ViT](03-vit/README.md)、[Swin Transformer](04-swin-transformer/README.md)

### P1 · 跨模态基础

[CLIP](05-clip/README.md)、[BLIP](06-blip/README.md)、[BLIP-2](07-blip-2/README.md)

### P1 · VLM 入门

[LLaVA](08-llava/README.md)、[LLaVA-1.5](09-llava-1.5/README.md)、[VLM 入门综述](10-vlm-survey/README.md)

### P1 · VLM 家族（扩展阅读）

[Qwen-VL](11-qwen-vl/README.md)、[Qwen2-VL](12-qwen2-vl/README.md)、[Qwen2.5-VL](13-qwen2.5-vl/README.md)、[Qwen3-VL](14-qwen3-vl/README.md)、[InternVL](15-internvl/README.md)、[InternVL 1.5](16-internvl-1.5/README.md)、[InternVL 2.5](17-internvl-2.5/README.md)、[InternVL3](18-internvl3/README.md)、[InternVL 3.5](19-internvl-3.5/README.md)、[GLM-4.1V / GLM-4.5V](20-glm-4.1v-4.5v/README.md)、[MiniCPM-V](21-minicpm-v/README.md)、[MiniCPM-V 4.5](22-minicpm-v-4.5/README.md)、[DeepSeek-VL](23-deepseek-vl/README.md)、[PaliGemma](24-paligemma/README.md)、[Seed1.5-VL](25-seed1.5-vl/README.md)、[Kimi-VL](26-kimi-vl/README.md)

### P2 · 架构与对齐

[Flamingo](27-flamingo/README.md)、[SigLIP](28-siglip/README.md)、[ImageBind](29-imagebind/README.md)、[InstructBLIP](30-instructblip/README.md)

### P2 · 设计与训练配方

[Prismatic VLMs](31-prismatic-vlms/README.md)、[What Matters When Building VLMs](32-what-matters-vlm/README.md)、[Cambrian-1](33-cambrian-1/README.md)、[LLaVA-OneVision](34-llava-onevision/README.md)、[Molmo & PixMo](35-molmo/README.md)

### P2 · 统一与全模态

[Florence-2](36-florence-2/README.md)、[Show-o](37-show-o/README.md)、[Janus](38-janus/README.md)、[Qwen2.5-Omni](39-qwen2.5-omni/README.md)

### P2 · 检索与视频

[ColPali](40-colpali/README.md)、[Video-LLaVA](41-video-llava/README.md)

返回 [根目录 README](../README.md) · 查看 [学习进度](../PROGRESS.md)。
