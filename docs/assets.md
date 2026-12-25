# 参考源码、权重与论文状态

> `courses/<类型>/<NN>-<slug>/code/` 中的参考 PyTorch 源码已纳入 Git（保留上游 commit、LICENSE；为控制体积裁剪了图片、视频、PDF、权重和大体积数据）。
> `courses/<类型>/<NN>-<slug>/weights/` 和 `courses/<类型>/<NN>-<slug>/paper/paper.pdf` 仍只保存在本地，不提交到 Git（体积与第三方许可原因）。
> 此表由 `scripts/fetch_assets.py` 根据本地目录状态生成，上游链接是权威来源。

## 路径约定

- 课程目录：`courses/<required|electives|case-library>/<类型>/<NN>-<slug>/`
- 源码：`courses/<类型>/<NN>-<slug>/code/<repo>/`
- 权重：`courses/<类型>/<NN>-<slug>/weights/<model>/`
- 论文：`courses/<类型>/<NN>-<slug>/paper/paper.pdf`

## 总计

- GitHub 参考源码：42/86 个仓库已纳入 Git
- 额外官方 HF 源码：Kimi-VL-HF（已纳入 Git）
- 权重：10/46 个已下载；其中 10 个标记为默认拉取
- 论文 PDF：41/75 篇已下载

## 逐课状态

| # | 课程 | GitHub 参考源码 | 权重 | 论文 PDF |
|---:|---|---|---|---|
| 01 | [基础诊断（数学·PyTorch·评测）](../courses/required/01-basic-diagnostics/01-p0-diagnostic/README.md) | [karpathy/micrograd](https://github.com/karpathy/micrograd)（待补齐）<br>[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)（待补齐） | — | [待下载](https://arxiv.org/abs/1802.01528) |
| 02 | [Transformer](../courses/required/02-llm-basics/02-transformer/README.md) | [harvardnlp/annotated-transformer](https://github.com/harvardnlp/annotated-transformer)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/1706.03762) |
| 03 | [LLM 组件：Tokenizer、归一化、激活与解码](../courses/required/02-llm-basics/03-llm-foundations/README.md) | [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)（待补齐） | — | [待下载](https://arxiv.org/abs/2302.13971) |
| 04 | [位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE](../courses/required/02-llm-basics/04-llm-position-encoding/README.md) | [lucidrains/rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch)（待补齐） | — | [待下载](https://arxiv.org/abs/2104.09864) |
| 05 | [优化器、学习率与训练工程](../courses/required/02-llm-basics/05-llm-training-optimizers/README.md) | [likyoo/pytorch_optimizer](https://github.com/likyoo/pytorch_optimizer)（待补齐）<br>[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)（待补齐） | — | [待下载](https://arxiv.org/abs/1711.05101) |
| 06 | [分布式训练与大规模系统](../courses/required/02-llm-basics/06-distributed-training/README.md) | [microsoft/DeepSpeed](https://github.com/microsoft/DeepSpeed)（待补齐） | — | [待下载](https://arxiv.org/abs/1910.02054) |
| 07 | [LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE](../courses/required/02-llm-basics/07-llm-inference-efficiency/README.md) | [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)（待补齐） | — | [待下载](https://arxiv.org/abs/1911.02150) |
| 08 | [ViT](../courses/required/03-vision-multimodal/08-vit/README.md) | [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch)（已纳入 Git） | [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224)（已下载） | [已下载](https://arxiv.org/abs/2010.11929) |
| 09 | [视觉自监督：对比学习与掩码建模](../courses/required/03-vision-multimodal/09-self-supervised-vision/README.md) | [sthalles/SimCLR](https://github.com/sthalles/SimCLR)（待补齐）<br>[facebookresearch/mae](https://github.com/facebookresearch/mae)（待补齐） | — | [待下载](https://arxiv.org/abs/2002.05709) |
| 10 | [视觉稠密任务：目标检测、分割、深度/姿态/光流](../courses/required/03-vision-multimodal/10-dense-vision/README.md) | [facebookresearch/detr](https://github.com/facebookresearch/detr)（待补齐） | [facebook/detr-resnet-50](https://huggingface.co/facebook/detr-resnet-50)（未下载（默认跳过）） | [待下载](https://arxiv.org/abs/2005.12872) |
| 11 | [CLIP](../courses/required/03-vision-multimodal/11-clip/README.md) | [openai/CLIP](https://github.com/openai/CLIP)（已纳入 Git） | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)（已下载） | [已下载](https://arxiv.org/abs/2103.00020) |
| 12 | [SigLIP](../courses/required/03-vision-multimodal/12-siglip/README.md) | [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)（已纳入 Git） | [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224)（已下载） | [已下载](https://arxiv.org/abs/2303.15343) |
| 13 | [多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck](../courses/required/03-vision-multimodal/13-multimodal-fusion/README.md) | [lucidrains/perceiver-pytorch](https://github.com/lucidrains/perceiver-pytorch)（待补齐） | — | [待下载](https://arxiv.org/abs/2103.03206) |
| 14 | [BLIP](../courses/required/03-vision-multimodal/14-blip/README.md) | [salesforce/BLIP](https://github.com/salesforce/BLIP)（已纳入 Git） | [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)（已下载） | [已下载](https://arxiv.org/abs/2201.12086) |
| 15 | [BLIP-2](../courses/required/03-vision-multimodal/15-blip-2/README.md) | [salesforce/LAVIS](https://github.com/salesforce/LAVIS)（已纳入 Git） | [Salesforce/blip2-opt-2.7b](https://huggingface.co/Salesforce/blip2-opt-2.7b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2301.12597) |
| 16 | [Flamingo](../courses/required/03-vision-multimodal/16-flamingo/README.md) | [mlfoundations/open_flamingo](https://github.com/mlfoundations/open_flamingo)（已纳入 Git） | [openflamingo/OpenFlamingo-4B-vitl-rpj3b-langinstruct](https://huggingface.co/openflamingo/OpenFlamingo-4B-vitl-rpj3b-langinstruct)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2204.14198) |
| 17 | [LLaVA](../courses/required/04-vlm-training/17-llava/README.md) | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA)（已纳入 Git） | [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2304.08485) |
| 18 | [LLaVA-1.5](../courses/required/04-vlm-training/18-llava-1.5/README.md) | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA)（已纳入 Git） | [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2310.03744) |
| 19 | [Prismatic VLMs](../courses/required/04-vlm-training/19-prismatic-vlms/README.md) | [TRI-ML/prismatic-vlms](https://github.com/TRI-ML/prismatic-vlms)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/2402.07865) |
| 20 | [What Matters When Building VLMs](../courses/required/04-vlm-training/20-what-matters-vlm/README.md) | [huggingface/transformers](https://github.com/huggingface/transformers)（已纳入 Git） | [HuggingFaceM4/idefics2-8b](https://huggingface.co/HuggingFaceM4/idefics2-8b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2405.02246) |
| 21 | [LLaVA-OneVision](../courses/required/04-vlm-training/21-llava-onevision/README.md) | [LLaVA-VL/LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT)（已纳入 Git） | [lmms-lab/llava-onevision-qwen2-0.5b-ov](https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov)（已下载）<br>[lmms-lab/llava-onevision-qwen2-7b-ov](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2408.03326) |
| 22 | [多模态数据工程：过滤、去重、配比与许可](../courses/required/05-data-eval-align-safety/22-multimodal-data/README.md) | [mlfoundations/datacomp](https://github.com/mlfoundations/datacomp)（待补齐）<br>[mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)（待补齐） | — | [待下载](https://arxiv.org/abs/2304.14108) |
| 23 | [多模态评测：指标、分层、异常样本与置信区间](../courses/required/05-data-eval-align-safety/23-multimodal-evaluation/README.md) | [open-compass/VLMEvalKit](https://github.com/open-compass/VLMEvalKit)（待补齐）<br>[open-compass/opencompass](https://github.com/open-compass/opencompass)（待补齐） | — | [待下载](https://arxiv.org/abs/2307.06281) |
| 24 | [多模态对齐与偏好优化：RLHF、DPO、GRPO](../courses/required/05-data-eval-align-safety/24-multimodal-alignment/README.md) | [huggingface/trl](https://github.com/huggingface/trl)（待补齐） | — | [待下载](https://arxiv.org/abs/2305.18290) |
| 25 | [安全、可靠性与可解释性](../courses/required/05-data-eval-align-safety/25-safety-reliability/README.md) | — | — | [待下载](https://arxiv.org/abs/2305.10355) |
| 26 | [扩散模型基础：DDPM/DDIM、Score 与 Guidance](../courses/electives/01-generation/26-diffusion-models/README.md) | [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch)（待补齐） | — | [待下载](https://arxiv.org/abs/2006.11239) |
| 27 | [图像编辑与可控生成](../courses/electives/01-generation/27-image-editing/README.md) | [lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet)（待补齐） | [lllyasviel/control_v11p_sd15_canny](https://huggingface.co/lllyasviel/control_v11p_sd15_canny)（未下载（默认跳过）） | [待下载](https://arxiv.org/abs/2302.05543) |
| 28 | [VQ-VAE、离散 token 与自回归视觉生成](../courses/electives/01-generation/28-vq-autoregressive-generation/README.md) | [lucidrains/vector-quantize-pytorch](https://github.com/lucidrains/vector-quantize-pytorch)（待补齐）<br>[CompVis/taming-transformers](https://github.com/CompVis/taming-transformers)（待补齐） | — | [待下载](https://arxiv.org/abs/1711.00937) |
| 29 | [Flow Matching、Rectified Flow 与 DiT](../courses/electives/01-generation/29-flow-matching-dit/README.md) | [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching)（待补齐）<br>[facebookresearch/DiT](https://github.com/facebookresearch/DiT)（待补齐） | — | [待下载](https://arxiv.org/abs/2210.02747) |
| 30 | [Florence-2](../courses/electives/01-generation/30-florence-2/README.md) | [huggingface/transformers](https://github.com/huggingface/transformers)（已纳入 Git） | [microsoft/Florence-2-base](https://huggingface.co/microsoft/Florence-2-base)（已下载） | [已下载](https://arxiv.org/abs/2311.06242) |
| 31 | [Show-o](../courses/electives/01-generation/31-show-o/README.md) | [showlab/Show-o](https://github.com/showlab/Show-o)（已纳入 Git） | [showlab/show-o](https://huggingface.co/showlab/show-o)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2408.12528) |
| 32 | [Janus](../courses/electives/01-generation/32-janus/README.md) | [deepseek-ai/Janus](https://github.com/deepseek-ai/Janus)（已纳入 Git） | [deepseek-ai/Janus-1.3B](https://huggingface.co/deepseek-ai/Janus-1.3B)（未下载（默认跳过））<br>[deepseek-ai/Janus-Pro-1B](https://huggingface.co/deepseek-ai/Janus-Pro-1B)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2410.13848) |
| 33 | [语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec](../courses/electives/02-audio/33-speech-recognition/README.md) | [openai/whisper](https://github.com/openai/whisper)（待补齐）<br>[facebookresearch/fairseq](https://github.com/facebookresearch/fairseq)（待补齐） | [openai/whisper-small](https://huggingface.co/openai/whisper-small)（未下载（默认跳过）） | [待下载](https://arxiv.org/abs/2212.04356) |
| 34 | [TTS、语音合成与音频生成](../courses/electives/02-audio/34-speech-audio-generation/README.md) | — | — | [待下载](https://arxiv.org/abs/1703.10135) |
| 35 | [音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer](../courses/electives/02-audio/35-audio-language-models/README.md) | [QwenLM/Qwen2-Audio](https://github.com/QwenLM/Qwen2-Audio)（待补齐）<br>[microsoft/msclap](https://github.com/microsoft/msclap)（待补齐） | [Qwen/Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)（未下载（默认跳过）） | [待下载](https://arxiv.org/abs/2407.10759) |
| 36 | [Qwen2.5-Omni](../courses/electives/02-audio/36-qwen2.5-omni/README.md) | [QwenLM/Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni)（已纳入 Git） | [Qwen/Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2503.20215) |
| 37 | [视频时序建模：Tubelet、时空 Attention、VideoMAE](../courses/electives/03-video/37-video-temporal-modeling/README.md) | [MCG-NJU/VideoMAE](https://github.com/MCG-NJU/VideoMAE)（待补齐） | — | [待下载](https://arxiv.org/abs/2203.12602) |
| 38 | [视频生成与世界模型](../courses/electives/03-video/38-video-generation/README.md) | [lucidrains/video-diffusion-pytorch](https://github.com/lucidrains/video-diffusion-pytorch)（待补齐） | — | [待下载](https://arxiv.org/abs/2204.03458) |
| 39 | [Video-LLaVA](../courses/electives/03-video/39-video-llava/README.md) | [PKU-YuanGroup/Video-LLaVA](https://github.com/PKU-YuanGroup/Video-LLaVA)（已纳入 Git） | [LanguageBind/Video-LLaVA-7B-hf](https://huggingface.co/LanguageBind/Video-LLaVA-7B-hf)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2311.10122) |
| 40 | [长视频理解：视觉 token 压缩、时间定位与长上下文](../courses/electives/03-video/40-long-video-understanding/README.md) | [NVlabs/LongVILA](https://github.com/NVlabs/LongVILA)（待补齐）<br>[EvolvingLMMs-Lab/LongVA](https://github.com/EvolvingLMMs-Lab/LongVA)（待补齐） | — | [待下载](https://arxiv.org/abs/2408.10188) |
| 41 | [检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用](../courses/electives/04-retrieval-doc/41-multimodal-retrieval/README.md) | [facebookresearch/DPR](https://github.com/facebookresearch/DPR)（待补齐）<br>[stanford-futuredata/ColBERT](https://github.com/stanford-futuredata/ColBERT)（待补齐） | — | [待下载](https://arxiv.org/abs/2004.04906) |
| 42 | [ColPali](../courses/electives/04-retrieval-doc/42-colpali/README.md) | [illuin-tech/colpali](https://github.com/illuin-tech/colpali)（已纳入 Git） | [vidore/colpali-v1.3](https://huggingface.co/vidore/colpali-v1.3)（已下载） | [已下载](https://arxiv.org/abs/2407.01449) |
| 43 | [OCR 与文档理解：OCR-free、版面与结构化输出](../courses/electives/04-retrieval-doc/43-ocr-document-understanding/README.md) | [clovaai/donut](https://github.com/clovaai/donut)（待补齐） | [naver-clova-ix/donut-base](https://huggingface.co/naver-clova-ix/donut-base)（未下载（默认跳过）） | [待下载](https://arxiv.org/abs/2111.15664) |
| 44 | [3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM](../courses/electives/05-3d-embodied-agent/44-3d-vision/README.md) | [yenchenlin/nerf-pytorch](https://github.com/yenchenlin/nerf-pytorch)（待补齐）<br>[graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting)（待补齐） | — | [待下载](https://arxiv.org/abs/2003.08934) |
| 45 | [3D 生成与具身仿真](../courses/electives/05-3d-embodied-agent/45-3d-generation-sim/README.md) | [ashawkey/stable-dreamfusion](https://github.com/ashawkey/stable-dreamfusion)（待补齐） | — | [待下载](https://arxiv.org/abs/2209.14988) |
| 46 | [具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy](../courses/electives/05-3d-embodied-agent/46-embodied-vla/README.md) | [openvla/openvla](https://github.com/openvla/openvla)（待补齐） | [openvla/openvla-7b](https://huggingface.co/openvla/openvla-7b)（未下载（默认跳过）） | [待下载](https://arxiv.org/abs/2406.09246) |
| 47 | [GUI Agent：屏幕理解、GUI Grounding 与长程操作](../courses/electives/05-3d-embodied-agent/47-gui-agent/README.md) | [OS-Copilot/OS-Atlas](https://github.com/OS-Copilot/OS-Atlas)（待补齐） | [OS-Copilot/OS-Atlas-Base-4B](https://huggingface.co/OS-Copilot/OS-Atlas-Base-4B)（未下载（默认跳过）） | [待下载](https://arxiv.org/abs/2410.23218) |
| 48 | [多模态 Agent 与工具调用](../courses/electives/05-3d-embodied-agent/48-multimodal-agent/README.md) | [web-arena-x/visualwebarena](https://github.com/web-arena-x/visualwebarena)（待补齐） | — | [待下载](https://arxiv.org/abs/2401.13649) |
| 49 | [多模态推理与测试时扩展：视觉搜索、CoT、自洽投票](../courses/electives/06-reasoning/49-multimodal-reasoning/README.md) | [penghao-wu/vstar](https://github.com/penghao-wu/vstar)（待补齐） | — | [待下载](https://arxiv.org/abs/2312.14135) |
| 50 | [VLM 部署与推理系统](../courses/electives/07-systems/50-vlm-deployment/README.md) | [vllm-project/vllm](https://github.com/vllm-project/vllm)（待补齐） | — | [待下载](https://arxiv.org/abs/2309.06180) |
| 51 | [领域应用与多语言](../courses/electives/08-domain/51-domain-multilingual/README.md) | [google-research/big_vision](https://github.com/google-research/big_vision)（待补齐） | — | [待下载](https://arxiv.org/abs/2209.06794) |
| 52 | [Capstone 端到端项目](../courses/electives/09-capstone/52-capstone/README.md) | [NVlabs/VILA](https://github.com/NVlabs/VILA)（待补齐） | — | [待下载](https://arxiv.org/abs/2312.07533) |
| 53 | [ResNet](../courses/case-library/01-vision-backbones/53-resnet/README.md) | [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/1512.03385) |
| 54 | [Swin Transformer](../courses/case-library/01-vision-backbones/54-swin-transformer/README.md) | [microsoft/Swin-Transformer](https://github.com/microsoft/Swin-Transformer)（已纳入 Git） | [microsoft/swin-tiny-patch4-window7-224](https://huggingface.co/microsoft/swin-tiny-patch4-window7-224)（已下载） | [已下载](https://arxiv.org/abs/2103.14030) |
| 55 | [VLM 入门综述](../courses/case-library/02-vlm-families/55-vlm-survey/README.md) | [openai/CLIP](https://github.com/openai/CLIP)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/2405.17247) |
| 56 | [Qwen-VL](../courses/case-library/02-vlm-families/56-qwen-vl/README.md) | [QwenLM/Qwen-VL](https://github.com/QwenLM/Qwen-VL)（已纳入 Git） | [Qwen/Qwen-VL-Chat-Int4](https://huggingface.co/Qwen/Qwen-VL-Chat-Int4)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2308.12966) |
| 57 | [Qwen2-VL](../courses/case-library/02-vlm-families/57-qwen2-vl/README.md) | [QwenLM/Qwen2-VL](https://github.com/QwenLM/Qwen2-VL)（已纳入 Git） | [Qwen/Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2409.12191) |
| 58 | [Qwen2.5-VL](../courses/case-library/02-vlm-families/58-qwen2.5-vl/README.md) | [QwenLM/Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)（已纳入 Git） | [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2502.13923) |
| 59 | [Qwen3-VL](../courses/case-library/02-vlm-families/59-qwen3-vl/README.md) | [QwenLM/Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)（已纳入 Git） | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)（已下载） | [已下载](https://arxiv.org/abs/2511.21631) |
| 60 | [InternVL](../courses/case-library/02-vlm-families/60-internvl/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL-Chat-V1-5](https://huggingface.co/OpenGVLab/InternVL-Chat-V1-5)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2312.14238) |
| 61 | [InternVL 1.5](../courses/case-library/02-vlm-families/61-internvl-1.5/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL-Chat-V1-5](https://huggingface.co/OpenGVLab/InternVL-Chat-V1-5)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2404.16821) |
| 62 | [InternVL 2.5](../courses/case-library/02-vlm-families/62-internvl-2.5/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL2_5-1B](https://huggingface.co/OpenGVLab/InternVL2_5-1B)（已下载） | [已下载](https://arxiv.org/abs/2412.05271) |
| 63 | [InternVL3](../courses/case-library/02-vlm-families/63-internvl3/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL3-2B](https://huggingface.co/OpenGVLab/InternVL3-2B)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2504.10479) |
| 64 | [InternVL 3.5](../courses/case-library/02-vlm-families/64-internvl-3.5/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL3_5-2B](https://huggingface.co/OpenGVLab/InternVL3_5-2B)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2508.18265) |
| 65 | [GLM-4.1V / GLM-4.5V](../courses/case-library/02-vlm-families/65-glm-4.1v-4.5v/README.md) | [zai-org/GLM-V](https://github.com/zai-org/GLM-V)（已纳入 Git） | [zai-org/GLM-4.1V-9B-Thinking](https://huggingface.co/zai-org/GLM-4.1V-9B-Thinking)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2507.01006) |
| 66 | [MiniCPM-V](../courses/case-library/02-vlm-families/66-minicpm-v/README.md) | [OpenBMB/MiniCPM-V](https://github.com/OpenBMB/MiniCPM-V)（已纳入 Git） | [openbmb/MiniCPM-V-2_6](https://huggingface.co/openbmb/MiniCPM-V-2_6)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2408.01800) |
| 67 | [MiniCPM-V 4.5](../courses/case-library/02-vlm-families/67-minicpm-v-4.5/README.md) | [OpenBMB/MiniCPM-V](https://github.com/OpenBMB/MiniCPM-V)（已纳入 Git） | [openbmb/MiniCPM-V-4_5](https://huggingface.co/openbmb/MiniCPM-V-4_5)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2509.18154) |
| 68 | [DeepSeek-VL](../courses/case-library/02-vlm-families/68-deepseek-vl/README.md) | [deepseek-ai/DeepSeek-VL](https://github.com/deepseek-ai/DeepSeek-VL)（已纳入 Git）<br>[deepseek-ai/DeepSeek-VL2](https://github.com/deepseek-ai/DeepSeek-VL2)（已纳入 Git） | [deepseek-ai/deepseek-vl-7b-chat](https://huggingface.co/deepseek-ai/deepseek-vl-7b-chat)（未下载（默认跳过））<br>[deepseek-ai/deepseek-vl2-tiny](https://huggingface.co/deepseek-ai/deepseek-vl2-tiny)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2403.05525) |
| 69 | [PaliGemma](../courses/case-library/02-vlm-families/69-paligemma/README.md) | [huggingface/transformers](https://github.com/huggingface/transformers)（已纳入 Git） | [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2407.07726) |
| 70 | [Seed1.5-VL](../courses/case-library/02-vlm-families/70-seed1.5-vl/README.md) | [ByteDance-Seed/Seed1.5-VL](https://github.com/ByteDance-Seed/Seed1.5-VL)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/2505.07062) |
| 71 | [Kimi-VL](../courses/case-library/02-vlm-families/71-kimi-vl/README.md) | [MoonshotAI/Kimi-VL](https://github.com/MoonshotAI/Kimi-VL)（已纳入 Git） | [moonshotai/Kimi-VL-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2504.07491) |
| 72 | [ImageBind](../courses/case-library/03-methods/72-imagebind/README.md) | [facebookresearch/ImageBind](https://github.com/facebookresearch/ImageBind)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/2305.05665) |
| 73 | [InstructBLIP](../courses/case-library/03-methods/73-instructblip/README.md) | [salesforce/LAVIS](https://github.com/salesforce/LAVIS)（已纳入 Git） | [Salesforce/instructblip-vicuna-7b](https://huggingface.co/Salesforce/instructblip-vicuna-7b)（未下载（默认跳过））<br>[Salesforce/instructblip-flan-t5-xl](https://huggingface.co/Salesforce/instructblip-flan-t5-xl)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2305.06500) |
| 74 | [Cambrian-1](../courses/case-library/03-methods/74-cambrian-1/README.md) | [cambrian-mllm/cambrian](https://github.com/cambrian-mllm/cambrian)（已纳入 Git） | [nyu-visionx/cambrian-phi3-3b](https://huggingface.co/nyu-visionx/cambrian-phi3-3b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2406.16860) |
| 75 | [Molmo & PixMo](../courses/case-library/03-methods/75-molmo/README.md) | [allenai/molmo](https://github.com/allenai/molmo)（已纳入 Git） | [allenai/Molmo-7B-D-0924](https://huggingface.co/allenai/Molmo-7B-D-0924)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2409.17146) |

## 权重说明

- **Transformer**：《Attention Is All You Need》原文没有公开统一的预训练权重；本课用 Tiny Shakespeare 从零训练。
- **ResNet**：ResNet-18/50 的 PyTorch 官方权重可直接用 torchvision.models 的 ResNet18_Weights/ResNet50_Weights 获取；本课从零训练 MiniResNet。
- **VLM 入门综述**：综述没有模型权重；CLIP 参考源码不包含权重。
- **Seed1.5-VL**：官方仓库以样例/API 为主，未发现可直接下载的完整权重；以仓库当前开放范围为准。
- **ImageBind**：权重通过官方仓库的 download 脚本获取（imagebind_huge.pth），非 Hugging Face; 代码和权重为非商业研究许可。
- **Prismatic VLMs**：权重未自动拉取；官方仓库说明的预训练 checkpoint 需要根据模型卡权限下载。
- **基础诊断（数学·PyTorch·评测）**：P0 不使用预训练权重；诊断和训练循环在本地小数据上完成。
- **LLM 组件：Tokenizer、归一化、激活与解码**：基础机制实验不加载大模型；真实任务可用任意小型 Llama/Qwen 权重。
- **位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE**：位置编码实验从零训练小模型；真实任务可使用公开 Llama/Qwen 权重。
- **优化器、学习率与训练工程**：优化器和显存实验不依赖预训练权重。
- **LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE**：KV cache/GQA 实验从零训练小模型；真实任务用小型 VLM 权重。
- **视觉自监督：对比学习与掩码建模**：机制实验从零训练小 CNN/ViT；真实任务可加载公开 MAE/DINO 权重。
- **多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck**：融合结构实验不依赖权重；真实任务用 OpenFlamingo/BLIP-2 的小型权重。
- **多模态数据工程：过滤、去重、配比与许可**：数据过滤实验使用小数据；OpenCLIP/CLIP 评分模型按需下载。
- **多模态评测：指标、分层、异常样本与置信区间**：评测工具本身不绑定权重；真实任务使用任意本地 VLM。
- **多模态对齐与偏好优化：RLHF、DPO、GRPO**：机制实验使用小模型和合成分偏好对；真实任务用 0.5B-3B VLM。
- **检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用**：检索实验可先用合成/小图像集；DPR/ColBERT 权重按需下载。
- **OCR 与文档理解：OCR-free、版面与结构化输出**：机制实验使用本地合成文字图像；不下载 Donut 也能完成。
- **多模态推理与测试时扩展：视觉搜索、CoT、自洽投票**：机制实验使用合成视觉推理任务；V* 权重较大，按需下载。
- **扩散模型基础：DDPM/DDIM、Score 与 Guidance**：DDPM/DDIM 实验在 2D toy 数据上从零训练。
- **VQ-VAE、离散 token 与自回归视觉生成**：VQ-VAE 实验在本地小图像上从零训练。
- **Flow Matching、Rectified Flow 与 DiT**：Flow Matching toy 实验从零训练；DiT 真实权重按需下载。
- **语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec**：机制实验只用合成音频；Whisper 权重按需下载。
- **音频-语言模型：CLAP、AudioCLIP、Qwen-Audio 与语音 tokenizer**：机制实验从合成音频训练小模型；音频 LLM 权重较大，按需下载。
- **视频时序建模：Tubelet、时空 Attention、VideoMAE**：时序机制实验在合成运动视频上从零训练；VideoMAE 权重按需下载。
- **长视频理解：视觉 token 压缩、时间定位与长上下文**：token 压缩实验使用合成长视频；长视频 VLM 权重较大，按需下载。
- **3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM**：NeRF 核心实验在解析/小场景上从零训练。
- **具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy**：机制实验使用合成动作轨迹；OpenVLA 权重按需下载。
- **GUI Agent：屏幕理解、GUI Grounding 与长程操作**：机制实验使用合成 UI 截图；真实截图实验按需下载 OS-Atlas 权重。
- **分布式训练与大规模系统**：本课机制实验在单进程/小张量上模拟 ZeRO 分片；不默认下载训练权重。
- **视觉稠密任务：目标检测、分割、深度/姿态/光流**：机制实验在合成图上从零训练 TinyDETR；官方 DETR 权重不默认下载。
- **安全、可靠性与可解释性**：本课机制实验使用合成 POPE 风格数据；不默认下载 VLM 或评测权重。
- **图像编辑与可控生成**：机制实验用合成条件 DDPM；ControlNet/SD 大权重不默认下载。
- **TTS、语音合成与音频生成**：本课从合成音频/音素训练 Tiny TTS 机制模型；Tacotron 或大模型权重不默认下载。
- **视频生成与世界模型**：机制实验在合成视频上训练 toy diffusion；视频生成大模型权重不默认下载。
- **3D 生成与具身仿真**：机制实验优化小型点云/GMM toy SDS；Stable-DreamFusion 与 SD 权重不默认下载。
- **多模态 Agent 与工具调用**：机制实验使用合成视觉网页环境；VisualWebArena 的真实网页和 VLM 权重不默认下载。
- **VLM 部署与推理系统**：机制实验模拟分页 KV cache 与调度；不默认下载模型权重。
- **领域应用与多语言**：机制实验使用合成多语言图文数据；PaLI 等模型权重不默认下载。
- **Capstone 端到端项目**：Capstone 机制实验使用合成数据闭环；VILA/LLaVA 权重按需自行下载。

## 使用方式

```bash
# 克隆所有 PyTorch 源码并下载论文
python scripts/fetch_assets.py

# 下载默认选中的小权重
python scripts/fetch_assets.py --weights

# 强制重下指定课程
python scripts/fetch_assets.py --only vit --code --force
```
