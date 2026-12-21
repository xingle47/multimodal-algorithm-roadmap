# 参考源码、权重与论文状态

> `courses/<slug>/code/` 中的参考 PyTorch 源码已纳入 Git（保留上游 commit、LICENSE；为控制体积裁剪了图片、视频、PDF、权重和大体积数据）。
> `courses/<slug>/weights/` 和 `courses/<slug>/paper/paper.pdf` 仍只保存在本地，不提交到 Git（体积与第三方许可原因）。
> 此表由 `scripts/fetch_assets.py` 根据本地目录状态生成，上游链接是权威来源。

## 路径约定

- 源码：`courses/<slug>/code/<repo>/`
- 权重：`courses/<slug>/weights/<model>/`
- 论文：`courses/<slug>/paper/paper.pdf`

## 总计

- GitHub 参考源码：42/42 个仓库已纳入 Git
- 额外官方 HF 源码：Kimi-VL-HF（已纳入 Git）
- 权重：10/39 个已下载；其中 10 个标记为默认拉取
- 论文 PDF：41/41 篇已下载

## 逐课状态

| # | 课程 | GitHub 参考源码 | 权重 | 论文 PDF |
|---:|---|---|---|---|
| 1 | [Transformer](../courses/01-transformer/README.md) | [harvardnlp/annotated-transformer](https://github.com/harvardnlp/annotated-transformer)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/1706.03762) |
| 2 | [ResNet](../courses/02-resnet/README.md) | [kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/1512.03385) |
| 3 | [ViT](../courses/03-vit/README.md) | [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch)（已纳入 Git） | [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224)（已下载） | [已下载](https://arxiv.org/abs/2010.11929) |
| 4 | [Swin Transformer](../courses/04-swin-transformer/README.md) | [microsoft/Swin-Transformer](https://github.com/microsoft/Swin-Transformer)（已纳入 Git） | [microsoft/swin-tiny-patch4-window7-224](https://huggingface.co/microsoft/swin-tiny-patch4-window7-224)（已下载） | [已下载](https://arxiv.org/abs/2103.14030) |
| 5 | [CLIP](../courses/05-clip/README.md) | [openai/CLIP](https://github.com/openai/CLIP)（已纳入 Git） | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)（已下载） | [已下载](https://arxiv.org/abs/2103.00020) |
| 6 | [BLIP](../courses/06-blip/README.md) | [salesforce/BLIP](https://github.com/salesforce/BLIP)（已纳入 Git） | [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)（已下载） | [已下载](https://arxiv.org/abs/2201.12086) |
| 7 | [BLIP-2](../courses/07-blip-2/README.md) | [salesforce/LAVIS](https://github.com/salesforce/LAVIS)（已纳入 Git） | [Salesforce/blip2-opt-2.7b](https://huggingface.co/Salesforce/blip2-opt-2.7b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2301.12597) |
| 8 | [LLaVA](../courses/08-llava/README.md) | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA)（已纳入 Git） | [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2304.08485) |
| 9 | [LLaVA-1.5](../courses/09-llava-1.5/README.md) | [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA)（已纳入 Git） | [liuhaotian/llava-v1.5-7b](https://huggingface.co/liuhaotian/llava-v1.5-7b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2310.03744) |
| 10 | [VLM 入门综述](../courses/10-vlm-survey/README.md) | [openai/CLIP](https://github.com/openai/CLIP)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/2405.17247) |
| 11 | [Qwen-VL](../courses/11-qwen-vl/README.md) | [QwenLM/Qwen-VL](https://github.com/QwenLM/Qwen-VL)（已纳入 Git） | [Qwen/Qwen-VL-Chat-Int4](https://huggingface.co/Qwen/Qwen-VL-Chat-Int4)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2308.12966) |
| 12 | [Qwen2-VL](../courses/12-qwen2-vl/README.md) | [QwenLM/Qwen2-VL](https://github.com/QwenLM/Qwen2-VL)（已纳入 Git） | [Qwen/Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2409.12191) |
| 13 | [Qwen2.5-VL](../courses/13-qwen2.5-vl/README.md) | [QwenLM/Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)（已纳入 Git） | [Qwen/Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2502.13923) |
| 14 | [Qwen3-VL](../courses/14-qwen3-vl/README.md) | [QwenLM/Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)（已纳入 Git） | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)（已下载） | [已下载](https://arxiv.org/abs/2511.21631) |
| 15 | [InternVL](../courses/15-internvl/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL-Chat-V1-5](https://huggingface.co/OpenGVLab/InternVL-Chat-V1-5)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2312.14238) |
| 16 | [InternVL 1.5](../courses/16-internvl-1.5/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL-Chat-V1-5](https://huggingface.co/OpenGVLab/InternVL-Chat-V1-5)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2404.16821) |
| 17 | [InternVL 2.5](../courses/17-internvl-2.5/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL2_5-1B](https://huggingface.co/OpenGVLab/InternVL2_5-1B)（已下载） | [已下载](https://arxiv.org/abs/2412.05271) |
| 18 | [InternVL3](../courses/18-internvl3/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL3-2B](https://huggingface.co/OpenGVLab/InternVL3-2B)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2504.10479) |
| 19 | [InternVL 3.5](../courses/19-internvl-3.5/README.md) | [OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL)（已纳入 Git） | [OpenGVLab/InternVL3_5-2B](https://huggingface.co/OpenGVLab/InternVL3_5-2B)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2508.18265) |
| 20 | [GLM-4.1V / GLM-4.5V](../courses/20-glm-4.1v-4.5v/README.md) | [zai-org/GLM-V](https://github.com/zai-org/GLM-V)（已纳入 Git） | [zai-org/GLM-4.1V-9B-Thinking](https://huggingface.co/zai-org/GLM-4.1V-9B-Thinking)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2507.01006) |
| 21 | [MiniCPM-V](../courses/21-minicpm-v/README.md) | [OpenBMB/MiniCPM-V](https://github.com/OpenBMB/MiniCPM-V)（已纳入 Git） | [openbmb/MiniCPM-V-2_6](https://huggingface.co/openbmb/MiniCPM-V-2_6)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2408.01800) |
| 22 | [MiniCPM-V 4.5](../courses/22-minicpm-v-4.5/README.md) | [OpenBMB/MiniCPM-V](https://github.com/OpenBMB/MiniCPM-V)（已纳入 Git） | [openbmb/MiniCPM-V-4_5](https://huggingface.co/openbmb/MiniCPM-V-4_5)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2509.18154) |
| 23 | [DeepSeek-VL](../courses/23-deepseek-vl/README.md) | [deepseek-ai/DeepSeek-VL](https://github.com/deepseek-ai/DeepSeek-VL)（已纳入 Git）<br>[deepseek-ai/DeepSeek-VL2](https://github.com/deepseek-ai/DeepSeek-VL2)（已纳入 Git） | [deepseek-ai/deepseek-vl-7b-chat](https://huggingface.co/deepseek-ai/deepseek-vl-7b-chat)（未下载（默认跳过））<br>[deepseek-ai/deepseek-vl2-tiny](https://huggingface.co/deepseek-ai/deepseek-vl2-tiny)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2403.05525) |
| 24 | [PaliGemma](../courses/24-paligemma/README.md) | [huggingface/transformers](https://github.com/huggingface/transformers)（已纳入 Git） | [google/paligemma-3b-pt-224](https://huggingface.co/google/paligemma-3b-pt-224)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2407.07726) |
| 25 | [Seed1.5-VL](../courses/25-seed1.5-vl/README.md) | [ByteDance-Seed/Seed1.5-VL](https://github.com/ByteDance-Seed/Seed1.5-VL)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/2505.07062) |
| 26 | [Kimi-VL](../courses/26-kimi-vl/README.md) | [MoonshotAI/Kimi-VL](https://github.com/MoonshotAI/Kimi-VL)（已纳入 Git） | [moonshotai/Kimi-VL-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2504.07491) |
| 27 | [Flamingo](../courses/27-flamingo/README.md) | [mlfoundations/open_flamingo](https://github.com/mlfoundations/open_flamingo)（已纳入 Git） | [openflamingo/OpenFlamingo-4B-vitl-rpj3b-langinstruct](https://huggingface.co/openflamingo/OpenFlamingo-4B-vitl-rpj3b-langinstruct)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2204.14198) |
| 28 | [SigLIP](../courses/28-siglip/README.md) | [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)（已纳入 Git） | [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224)（已下载） | [已下载](https://arxiv.org/abs/2303.15343) |
| 29 | [ImageBind](../courses/29-imagebind/README.md) | [facebookresearch/ImageBind](https://github.com/facebookresearch/ImageBind)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/2305.05665) |
| 30 | [InstructBLIP](../courses/30-instructblip/README.md) | [salesforce/LAVIS](https://github.com/salesforce/LAVIS)（已纳入 Git） | [Salesforce/instructblip-vicuna-7b](https://huggingface.co/Salesforce/instructblip-vicuna-7b)（未下载（默认跳过））<br>[Salesforce/instructblip-flan-t5-xl](https://huggingface.co/Salesforce/instructblip-flan-t5-xl)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2305.06500) |
| 31 | [Prismatic VLMs](../courses/31-prismatic-vlms/README.md) | [TRI-ML/prismatic-vlms](https://github.com/TRI-ML/prismatic-vlms)（已纳入 Git） | — | [已下载](https://arxiv.org/abs/2402.07865) |
| 32 | [What Matters When Building VLMs](../courses/32-what-matters-vlm/README.md) | [huggingface/transformers](https://github.com/huggingface/transformers)（已纳入 Git） | [HuggingFaceM4/idefics2-8b](https://huggingface.co/HuggingFaceM4/idefics2-8b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2405.02246) |
| 33 | [Cambrian-1](../courses/33-cambrian-1/README.md) | [cambrian-mllm/cambrian](https://github.com/cambrian-mllm/cambrian)（已纳入 Git） | [nyu-visionx/cambrian-phi3-3b](https://huggingface.co/nyu-visionx/cambrian-phi3-3b)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2406.16860) |
| 34 | [LLaVA-OneVision](../courses/34-llava-onevision/README.md) | [LLaVA-VL/LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT)（已纳入 Git） | [lmms-lab/llava-onevision-qwen2-0.5b-ov](https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov)（已下载）<br>[lmms-lab/llava-onevision-qwen2-7b-ov](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2408.03326) |
| 35 | [Molmo & PixMo](../courses/35-molmo/README.md) | [allenai/molmo](https://github.com/allenai/molmo)（已纳入 Git） | [allenai/Molmo-7B-D-0924](https://huggingface.co/allenai/Molmo-7B-D-0924)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2409.17146) |
| 36 | [Florence-2](../courses/36-florence-2/README.md) | [huggingface/transformers](https://github.com/huggingface/transformers)（已纳入 Git） | [microsoft/Florence-2-base](https://huggingface.co/microsoft/Florence-2-base)（已下载） | [已下载](https://arxiv.org/abs/2311.06242) |
| 37 | [Show-o](../courses/37-show-o/README.md) | [showlab/Show-o](https://github.com/showlab/Show-o)（已纳入 Git） | [showlab/show-o](https://huggingface.co/showlab/show-o)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2408.12528) |
| 38 | [Janus](../courses/38-janus/README.md) | [deepseek-ai/Janus](https://github.com/deepseek-ai/Janus)（已纳入 Git） | [deepseek-ai/Janus-1.3B](https://huggingface.co/deepseek-ai/Janus-1.3B)（未下载（默认跳过））<br>[deepseek-ai/Janus-Pro-1B](https://huggingface.co/deepseek-ai/Janus-Pro-1B)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2410.13848) |
| 39 | [Qwen2.5-Omni](../courses/39-qwen2.5-omni/README.md) | [QwenLM/Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni)（已纳入 Git） | [Qwen/Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2503.20215) |
| 40 | [ColPali](../courses/40-colpali/README.md) | [illuin-tech/colpali](https://github.com/illuin-tech/colpali)（已纳入 Git） | [vidore/colpali-v1.3](https://huggingface.co/vidore/colpali-v1.3)（已下载） | [已下载](https://arxiv.org/abs/2407.01449) |
| 41 | [Video-LLaVA](../courses/41-video-llava/README.md) | [PKU-YuanGroup/Video-LLaVA](https://github.com/PKU-YuanGroup/Video-LLaVA)（已纳入 Git） | [LanguageBind/Video-LLaVA-7B-hf](https://huggingface.co/LanguageBind/Video-LLaVA-7B-hf)（未下载（默认跳过）） | [已下载](https://arxiv.org/abs/2311.10122) |

## 权重说明

- **Transformer**：《Attention Is All You Need》原文没有公开统一的预训练权重；本课用 Tiny Shakespeare 从零训练。
- **ResNet**：ResNet-18/50 的 PyTorch 官方权重可直接用 torchvision.models 的 ResNet18_Weights/ResNet50_Weights 获取；本课从零训练 MiniResNet。
- **VLM 入门综述**：综述没有模型权重；CLIP 参考源码不包含权重。
- **Seed1.5-VL**：官方仓库以样例/API 为主，未发现可直接下载的完整权重；以仓库当前开放范围为准。
- **ImageBind**：权重通过官方仓库的 download 脚本获取（imagebind_huge.pth），非 Hugging Face; 代码和权重为非商业研究许可。
- **Prismatic VLMs**：权重未自动拉取；官方仓库说明的预训练 checkpoint 需要根据模型卡权限下载。

## 使用方式

```bash
# 克隆所有 PyTorch 源码并下载论文
python scripts/fetch_assets.py

# 下载默认选中的小权重
python scripts/fetch_assets.py --weights

# 强制重下指定课程
python scripts/fetch_assets.py --only 03-vit --code --force
```
