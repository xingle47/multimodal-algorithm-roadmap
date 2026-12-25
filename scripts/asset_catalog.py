"""Per-course asset mapping: PyTorch code, Hugging Face weights, papers.

Reference PyTorch code is vendored under courses/<slug>/code and tracked in
Git, with upstream commit and license information preserved. Model weights and
paper PDFs stay local under weights/ and paper/ and are gitignored. The tracked
docs/assets.md records the local status and upstream links.
"""

from __future__ import annotations


def code(
    repo: str,
    *,
    kind: str = "official_pytorch",
    dir: str | None = None,
    sparse: list[str] | None = None,
    note: str = "",
) -> dict:
    """Describe one code checkout."""
    return {
        "repo": repo,
        "kind": kind,
        "dir": dir or repo.split("/")[-1],
        "sparse": sparse or [],
        "note": note,
    }


def weight(
    repo: str,
    *,
    download: bool = False,
    size_gb: float | None = None,
    note: str = "",
) -> dict:
    """Describe one Hugging Face checkpoint repository."""
    return {
        "repo": repo,
        "local": repo.split("/")[-1],
        "download": download,
        "size_gb": size_gb,
        "note": note,
    }


ASSETS: dict[str, dict] = {
    "transformer": {
        "code": [
            code(
                "harvardnlp/annotated-transformer",
                kind="community_pytorch",
                note="官方 Tensor2Tensor 是 TensorFlow；这里用高 star 的 PyTorch 逐行复刻。",
            )
        ],
        "weights": [],
        "weights_note": "《Attention Is All You Need》原文没有公开统一的预训练权重；本课用 Tiny Shakespeare 从零训练。",
    },
    "resnet": {
        "code": [
            code(
                "kuangliu/pytorch-cifar",
                kind="community_pytorch",
                note="原论文官方代码是 Caffe；PyTorch 官方实现见 torchvision，本仓库选中这个高 star CIFAR 复刻做对照。",
            )
        ],
        "weights": [],
        "weights_note": "ResNet-18/50 的 PyTorch 官方权重可直接用 torchvision.models 的 ResNet18_Weights/ResNet50_Weights 获取；本课从零训练 MiniResNet。",
    },
    "vit": {
        "code": [
            code(
                "lucidrains/vit-pytorch",
                kind="community_pytorch",
                note="原论文官方代码是 JAX/Flax；这里使用高 star 的 PyTorch 复刻。",
            )
        ],
        "weights": [
            weight("google/vit-base-patch16-224", download=True, size_gb=1.29)
        ],
        "weights_note": "",
    },
    "swin-transformer": {
        "code": [code("microsoft/Swin-Transformer", kind="official_pytorch")],
        "weights": [
            weight("microsoft/swin-tiny-patch4-window7-224", download=True, size_gb=0.32)
        ],
        "weights_note": "",
    },
    "clip": {
        "code": [code("openai/CLIP", kind="official_pytorch")],
        "weights": [
            weight("openai/clip-vit-base-patch32", download=True, size_gb=1.69)
        ],
        "weights_note": "",
    },
    "blip": {
        "code": [code("salesforce/BLIP", kind="official_pytorch")],
        "weights": [
            weight("Salesforce/blip-image-captioning-base", download=True, size_gb=1.84)
        ],
        "weights_note": "",
    },
    "blip-2": {
        "code": [code("salesforce/LAVIS", kind="official_pytorch", dir="LAVIS")],
        "weights": [
            weight("Salesforce/blip2-opt-2.7b", download=False, size_gb=28.39, note="体积大，后续按需拉取")
        ],
        "weights_note": "",
    },
    "llava": {
        "code": [code("haotian-liu/LLaVA", kind="official_pytorch")],
        "weights": [
            weight("liuhaotian/llava-v1.5-7b", download=False, size_gb=12.63, note="原版权重可从项目页获取；该目录体积较大，默认不拉取")
        ],
        "weights_note": "",
    },
    "llava-1.5": {
        "code": [code("haotian-liu/LLaVA", kind="official_pytorch")],
        "weights": [
            weight("liuhaotian/llava-v1.5-7b", download=False, size_gb=12.63, note="7B 权重约 12.6GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "vlm-survey": {
        "code": [
            code(
                "openai/CLIP",
                kind="reference_high_star_pytorch",
                note="综述本身没有官方实现；用对比式 VLM 的代表性高星 PyTorch 实现 CLIP 作为参考代码。",
            )
        ],
        "weights": [],
        "weights_note": "综述没有模型权重；CLIP 参考源码不包含权重。",
    },
    "qwen-vl": {
        "code": [code("QwenLM/Qwen-VL", kind="official_pytorch")],
        "weights": [
            weight("Qwen/Qwen-VL-Chat-Int4", download=False, size_gb=9.08, note="官方 Int4 权重约 9GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "qwen2-vl": {
        "code": [
            code(
                "QwenLM/Qwen2-VL",
                kind="official_pytorch",
                note="上游已重定向到 QwenLM/Qwen3-VL；克隆得到当前官方仓库。",
            )
        ],
        "weights": [
            weight("Qwen/Qwen2-VL-2B-Instruct", download=False, size_gb=4.13, note="2B 权重，后续按需拉取")
        ],
        "weights_note": "",
    },
    "qwen2.5-vl": {
        "code": [
            code(
                "QwenLM/Qwen2.5-VL",
                kind="official_pytorch",
                note="上游已重定向到 QwenLM/Qwen3-VL；克隆得到当前官方仓库。",
            )
        ],
        "weights": [
            weight("Qwen/Qwen2.5-VL-3B-Instruct", download=False, size_gb=7.00, note="3B 权重约 7GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "qwen3-vl": {
        "code": [code("QwenLM/Qwen3-VL", kind="official_pytorch")],
        "weights": [
            weight("Qwen/Qwen3-VL-2B-Instruct", download=True, size_gb=3.97)
        ],
        "weights_note": "",
    },
    "internvl": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL-Chat-V1-5", download=False, size_gb=47.53, note="体积大，默认不拉取")
        ],
        "weights_note": "",
    },
    "internvl-1.5": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL-Chat-V1-5", download=False, size_gb=47.53, note="V1-5 权重约 47GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "internvl-2.5": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL2_5-1B", download=True, size_gb=1.76)
        ],
        "weights_note": "",
    },
    "internvl3": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL3-2B", download=False, size_gb=3.90, note="2B 权重，后续按需拉取")
        ],
        "weights_note": "",
    },
    "internvl-3.5": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL3_5-2B", download=False, size_gb=4.39, note="2B 权重，后续按需拉取")
        ],
        "weights_note": "",
    },
    "glm-4.1v-4.5v": {
        "code": [code("zai-org/GLM-V", kind="official_pytorch")],
        "weights": [
            weight("zai-org/GLM-4.1V-9B-Thinking", download=False, size_gb=19.19, note="9B 权重约 19GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "minicpm-v": {
        "code": [code("OpenBMB/MiniCPM-V", kind="official_pytorch")],
        "weights": [
            weight("openbmb/MiniCPM-V-2_6", download=False, size_gb=15.10, note="模型卡为 gated，且约 15GB；默认不拉取")
        ],
        "weights_note": "",
    },
    "minicpm-v-4.5": {
        "code": [code("OpenBMB/MiniCPM-V", kind="official_pytorch")],
        "weights": [
            weight("openbmb/MiniCPM-V-4_5", download=False, size_gb=16.21, note="8B 权重约 16GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "deepseek-vl": {
        "code": [
            code("deepseek-ai/DeepSeek-VL", kind="official_pytorch"),
            code("deepseek-ai/DeepSeek-VL2", kind="official_pytorch"),
        ],
        "weights": [
            weight("deepseek-ai/deepseek-vl-7b-chat", download=False, size_gb=13.68, note="7B 权重，默认不拉取"),
            weight("deepseek-ai/deepseek-vl2-tiny", download=False, size_gb=6.28, note="VL2-Tiny 约 6GB，默认不拉取"),
        ],
        "weights_note": "",
    },
    "paligemma": {
        "code": [
            code(
                "huggingface/transformers",
                kind="official_hf_pytorch",
                dir="transformers-paligemma",
                sparse=["src/transformers/models/paligemma"],
                note="PaliGemma 官方训练代码是 JAX big_vision；PyTorch 实现位于 Transformers。",
            ),
        ],
        "weights": [
            weight("google/paligemma-3b-pt-224", download=False, size_gb=10.91, note="gated/manual，需要接受模型许可后才能下载")
        ],
        "weights_note": "",
    },
    "seed1.5-vl": {
        "code": [code("ByteDance-Seed/Seed1.5-VL", kind="official_pytorch")],
        "weights": [],
        "weights_note": "官方仓库以样例/API 为主，未发现可直接下载的完整权重；以仓库当前开放范围为准。",
    },
    "kimi-vl": {
        "code": [
            code(
                "MoonshotAI/Kimi-VL",
                kind="official_github_project",
                note="官方 GitHub 仓库是项目说明/模型卡，不含建模代码；官方 PyTorch 代码在 Hugging Face 模型仓库，已另存为 code/Kimi-VL-HF。",
            )
        ],
        "weights": [
            weight("moonshotai/Kimi-VL-A3B-Instruct", download=False, size_gb=30.57, note="总参数约 16B，32GB 5090 上建议量化，默认不拉取")
        ],
        "weights_note": "",
    },
    "flamingo": {
        "code": [
            code(
                "mlfoundations/open_flamingo",
                kind="community_pytorch",
                note="DeepMind 未公开 Flamingo 官方代码；OpenFlamingo 是高 star 的 PyTorch 复刻。",
            )
        ],
        "weights": [
            weight("openflamingo/OpenFlamingo-4B-vitl-rpj3b-langinstruct", download=False, size_gb=4.54, note="4B 复刻权重，后续按需拉取")
        ],
        "weights_note": "",
    },
    "siglip": {
        "code": [
            code(
                "mlfoundations/open_clip",
                kind="community_pytorch",
                note="官方代码是 JAX big_vision；OpenCLIP 是高 star PyTorch 实现并支持 SigLIP。",
            )
        ],
        "weights": [
            weight("google/siglip-base-patch16-224", download=True, size_gb=1.52)
        ],
        "weights_note": "",
    },
    "imagebind": {
        "code": [code("facebookresearch/ImageBind", kind="official_pytorch")],
        "weights": [],
        "weights_note": "权重通过官方仓库的 download 脚本获取（imagebind_huge.pth），非 Hugging Face; 代码和权重为非商业研究许可。",
    },
    "instructblip": {
        "code": [code("salesforce/LAVIS", kind="official_pytorch")],
        "weights": [
            weight("Salesforce/instructblip-vicuna-7b", download=False, size_gb=58.97, note="体积大，默认不拉取"),
            weight("Salesforce/instructblip-flan-t5-xl", download=False, size_gb=29.98, note="体积大，默认不拉取"),
        ],
        "weights_note": "",
    },
    "prismatic-vlms": {
        "code": [code("TRI-ML/prismatic-vlms", kind="official_pytorch")],
        "weights": [],
        "weights_note": "权重未自动拉取；官方仓库说明的预训练 checkpoint 需要根据模型卡权限下载。",
    },
    "what-matters-vlm": {
        "code": [
            code(
                "huggingface/transformers",
                kind="official_hf_pytorch",
                dir="transformers-idefics2",
                sparse=["src/transformers/models/idefics2"],
                note="论文没有独立 GitHub 仓库；Idefics2 的 PyTorch 实现位于 Transformers。",
            )
        ],
        "weights": [
            weight("HuggingFaceM4/idefics2-8b", download=False, size_gb=31.31, note="8B 权重约 31GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "cambrian-1": {
        "code": [code("cambrian-mllm/cambrian", kind="official_pytorch")],
        "weights": [
            weight("nyu-visionx/cambrian-phi3-3b", download=False, size_gb=15.25, note="3B 权重约 15GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "llava-onevision": {
        "code": [code("LLaVA-VL/LLaVA-NeXT", kind="official_pytorch")],
        "weights": [
            weight("lmms-lab/llava-onevision-qwen2-0.5b-ov", download=True, size_gb=1.68),
            weight("lmms-lab/llava-onevision-qwen2-7b-ov", download=False, size_gb=14.97, note="7B 权重约 15GB，默认不拉取"),
        ],
        "weights_note": "",
    },
    "molmo": {
        "code": [code("allenai/molmo", kind="official_pytorch")],
        "weights": [
            weight("allenai/Molmo-7B-D-0924", download=False, size_gb=29.89, note="7B 权重约 30GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "florence-2": {
        "code": [
            code(
                "huggingface/transformers",
                kind="official_hf_pytorch",
                dir="transformers-florence2",
                sparse=["src/transformers/models/florence2"],
                note="Microsoft 未单独发布 Florence-2 的 PyTorch 训练仓库；这里使用 Transformers 中的 PyTorch 实现。",
            )
        ],
        "weights": [
            weight("microsoft/Florence-2-base", download=True, size_gb=0.87)
        ],
        "weights_note": "",
    },
    "show-o": {
        "code": [code("showlab/Show-o", kind="official_pytorch")],
        "weights": [
            weight("showlab/show-o", download=False, size_gb=5.39, note="统一生成权重约 5GB，后续按需拉取")
        ],
        "weights_note": "",
    },
    "janus": {
        "code": [code("deepseek-ai/Janus", kind="official_pytorch")],
        "weights": [
            weight("deepseek-ai/Janus-1.3B", download=False, size_gb=3.90, note="1.3B 权重，后续按需拉取"),
            weight("deepseek-ai/Janus-Pro-1B", download=False, size_gb=3.90, note="Janus-Pro 1B 权重，后续按需拉取"),
        ],
        "weights_note": "",
    },
    "qwen2.5-omni": {
        "code": [code("QwenLM/Qwen2.5-Omni", kind="official_pytorch")],
        "weights": [
            weight("Qwen/Qwen2.5-Omni-3B", download=False, size_gb=11.17, note="3B 权重约 11GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "colpali": {
        "code": [code("illuin-tech/colpali", kind="official_pytorch")],
        "weights": [
            weight("vidore/colpali-v1.3", download=True, size_gb=0.11)
        ],
        "weights_note": "",
    },
    "video-llava": {
        "code": [code("PKU-YuanGroup/Video-LLaVA", kind="official_pytorch")],
        "weights": [
            weight("LanguageBind/Video-LLaVA-7B-hf", download=False, size_gb=13.72, note="7B 权重约 14GB，默认不拉取")
        ],
        "weights_note": "",
    },
    # 新增的基础与方向课程的资源映射。
    # 当前环境若无法访问 GitHub，先用各课 code/reference.py 的离线参考实现；
    # 网络恢复后运行 fetch_assets.py 会将这些上游仓库拉入 code/。
    "p0-diagnostic": {
        "code": [
            code(
                "karpathy/micrograd",
                kind="community_pytorch",
                note="纯 Python 的反向传播教学实现；本课主要用它理解 autograd，不是 PyTorch 项目。",
            ),
            code("karpathy/nanoGPT", kind="community_pytorch"),
        ],
        "weights": [],
        "weights_note": "P0 不使用预训练权重；诊断和训练循环在本地小数据上完成。",
    },
    "llm-foundations": {
        "code": [code("karpathy/nanoGPT", kind="community_pytorch")],
        "weights": [],
        "weights_note": "基础机制实验不加载大模型；真实任务可用任意小型 Llama/Qwen 权重。",
    },
    "llm-position-encoding": {
        "code": [code("lucidrains/rotary-embedding-torch", kind="community_pytorch")],
        "weights": [],
        "weights_note": "位置编码实验从零训练小模型；真实任务可使用公开 Llama/Qwen 权重。",
    },
    "llm-training-optimizers": {
        "code": [
            code("likyoo/pytorch_optimizer", kind="community_pytorch"),
            code("karpathy/nanoGPT", kind="community_pytorch"),
        ],
        "weights": [],
        "weights_note": "优化器和显存实验不依赖预训练权重。",
    },
    "llm-inference-efficiency": {
        "code": [code("Dao-AILab/flash-attention", kind="official_pytorch")],
        "weights": [],
        "weights_note": "KV cache/GQA 实验从零训练小模型；真实任务用小型 VLM 权重。",
    },
    "self-supervised-vision": {
        "code": [
            code("sthalles/SimCLR", kind="community_pytorch"),
            code("facebookresearch/mae", kind="official_pytorch"),
        ],
        "weights": [],
        "weights_note": "机制实验从零训练小 CNN/ViT；真实任务可加载公开 MAE/DINO 权重。",
    },
    "multimodal-fusion": {
        "code": [code("lucidrains/perceiver-pytorch", kind="community_pytorch")],
        "weights": [],
        "weights_note": "融合结构实验不依赖权重；真实任务用 OpenFlamingo/BLIP-2 的小型权重。",
    },
    "multimodal-data": {
        "code": [
            code("mlfoundations/datacomp", kind="official_pytorch"),
            code("mlfoundations/open_clip", kind="community_pytorch"),
        ],
        "weights": [],
        "weights_note": "数据过滤实验使用小数据；OpenCLIP/CLIP 评分模型按需下载。",
    },
    "multimodal-evaluation": {
        "code": [
            code("open-compass/VLMEvalKit", kind="community_pytorch"),
            code("open-compass/opencompass", kind="community_pytorch"),
        ],
        "weights": [],
        "weights_note": "评测工具本身不绑定权重；真实任务使用任意本地 VLM。",
    },
    "multimodal-alignment": {
        "code": [code("huggingface/trl", kind="community_pytorch")],
        "weights": [],
        "weights_note": "机制实验使用小模型和合成分偏好对；真实任务用 0.5B-3B VLM。",
    },
    "multimodal-retrieval": {
        "code": [
            code("facebookresearch/DPR", kind="official_pytorch"),
            code("stanford-futuredata/ColBERT", kind="official_pytorch"),
        ],
        "weights": [],
        "weights_note": "检索实验可先用合成/小图像集；DPR/ColBERT 权重按需下载。",
    },
    "ocr-document-understanding": {
        "code": [code("clovaai/donut", kind="official_pytorch")],
        "weights": [
            weight("naver-clova-ix/donut-base", download=False, size_gb=0.78, note="真实文档实验按需下载")
        ],
        "weights_note": "机制实验使用本地合成文字图像；不下载 Donut 也能完成。",
    },
    "multimodal-reasoning": {
        "code": [code("penghao-wu/vstar", kind="official_pytorch")],
        "weights": [],
        "weights_note": "机制实验使用合成视觉推理任务；V* 权重较大，按需下载。",
    },
    "diffusion-models": {
        "code": [code("lucidrains/denoising-diffusion-pytorch", kind="community_pytorch")],
        "weights": [],
        "weights_note": "DDPM/DDIM 实验在 2D toy 数据上从零训练。",
    },
    "vq-autoregressive-generation": {
        "code": [
            code("lucidrains/vector-quantize-pytorch", kind="community_pytorch"),
            code("CompVis/taming-transformers", kind="official_pytorch"),
        ],
        "weights": [],
        "weights_note": "VQ-VAE 实验在本地小图像上从零训练。",
    },
    "flow-matching-dit": {
        "code": [
            code("facebookresearch/flow_matching", kind="official_pytorch"),
            code("facebookresearch/DiT", kind="official_pytorch"),
        ],
        "weights": [],
        "weights_note": "Flow Matching toy 实验从零训练；DiT 真实权重按需下载。",
    },
    "speech-recognition": {
        "code": [
            code("openai/whisper", kind="official_pytorch"),
            code(
                "facebookresearch/fairseq",
                kind="official_pytorch",
                sparse=["examples/wav2vec"],
                note="wav2vec 2.0 官方代码位于 fairseq 的 examples/wav2vec。",
            ),
        ],
        "weights": [
            weight("openai/whisper-small", download=False, size_gb=0.97, note="Whisper small 真实转写实验")
        ],
        "weights_note": "机制实验只用合成音频；Whisper 权重按需下载。",
    },
    "audio-language-models": {
        "code": [
            code("QwenLM/Qwen2-Audio", kind="official_pytorch"),
            code("microsoft/msclap", kind="official_pytorch"),
        ],
        "weights": [
            weight("Qwen/Qwen2-Audio-7B-Instruct", download=False, size_gb=16.0, note="7B，显存不足时用量化或仅读代码")
        ],
        "weights_note": "机制实验从合成音频训练小模型；音频 LLM 权重较大，按需下载。",
    },
    "video-temporal-modeling": {
        "code": [code("MCG-NJU/VideoMAE", kind="official_pytorch")],
        "weights": [],
        "weights_note": "时序机制实验在合成运动视频上从零训练；VideoMAE 权重按需下载。",
    },
    "long-video-understanding": {
        "code": [
            code("NVlabs/LongVILA", kind="official_pytorch"),
            code("EvolvingLMMs-Lab/LongVA", kind="official_pytorch"),
        ],
        "weights": [],
        "weights_note": "token 压缩实验使用合成长视频；长视频 VLM 权重较大，按需下载。",
    },
    "3d-vision": {
        "code": [
            code("yenchenlin/nerf-pytorch", kind="community_pytorch"),
            code("graphdeco-inria/gaussian-splatting", kind="official_pytorch"),
        ],
        "weights": [],
        "weights_note": "NeRF 核心实验在解析/小场景上从零训练。",
    },
    "embodied-vla": {
        "code": [code("openvla/openvla", kind="official_pytorch")],
        "weights": [
            weight("openvla/openvla-7b", download=False, size_gb=15.0, note="7B，LoRA/离线评估按需下载")
        ],
        "weights_note": "机制实验使用合成动作轨迹；OpenVLA 权重按需下载。",
    },
    "gui-agent": {
        "code": [code("OS-Copilot/OS-Atlas", kind="official_pytorch")],
        "weights": [
            weight("OS-Copilot/OS-Atlas-Base-4B", download=False, size_gb=9.0, note="4B，真实 grounding 按需下载")
        ],
        "weights_note": "机制实验使用合成 UI 截图；真实截图实验按需下载 OS-Atlas 权重。",
    },
    "distributed-training": {
        "code": [code("microsoft/DeepSpeed", kind="official_pytorch")],
        "weights": [],
        "weights_note": "本课机制实验在单进程/小张量上模拟 ZeRO 分片；不默认下载训练权重。",
    },
    "dense-vision": {
        "code": [code("facebookresearch/detr", kind="official_pytorch")],
        "weights": [
            weight("facebook/detr-resnet-50", download=False, size_gb=0.16, note="检测器权重，按需下载")
        ],
        "weights_note": "机制实验在合成图上从零训练 TinyDETR；官方 DETR 权重不默认下载。",
    },
    "safety-reliability": {
        "code": [],
        "weights": [],
        "weights_note": "本课机制实验使用合成 POPE 风格数据；不默认下载 VLM 或评测权重。",
    },
    "image-editing": {
        "code": [code("lllyasviel/ControlNet", kind="official_pytorch")],
        "weights": [
            weight("lllyasviel/control_v11p_sd15_canny", download=False, size_gb=1.45, note="ControlNet 权重，约 1.5GB，按需下载")
        ],
        "weights_note": "机制实验用合成条件 DDPM；ControlNet/SD 大权重不默认下载。",
    },
    "speech-audio-generation": {
        "code": [],
        "weights": [],
        "weights_note": "本课从合成音频/音素训练 Tiny TTS 机制模型；Tacotron 或大模型权重不默认下载。",
    },
    "video-generation": {
        "code": [code("lucidrains/video-diffusion-pytorch", kind="community_pytorch")],
        "weights": [],
        "weights_note": "机制实验在合成视频上训练 toy diffusion；视频生成大模型权重不默认下载。",
    },
    "3d-generation-sim": {
        "code": [code("ashawkey/stable-dreamfusion", kind="community_pytorch")],
        "weights": [],
        "weights_note": "机制实验优化小型点云/GMM toy SDS；Stable-DreamFusion 与 SD 权重不默认下载。",
    },
    "multimodal-agent": {
        "code": [code("web-arena-x/visualwebarena", kind="official_pytorch")],
        "weights": [],
        "weights_note": "机制实验使用合成视觉网页环境；VisualWebArena 的真实网页和 VLM 权重不默认下载。",
    },
    "vlm-deployment": {
        "code": [code("vllm-project/vllm", kind="official_pytorch")],
        "weights": [],
        "weights_note": "机制实验模拟分页 KV cache 与调度；不默认下载模型权重。",
    },
    "domain-multilingual": {
        "code": [code("google-research/big_vision", kind="official_pytorch")],
        "weights": [],
        "weights_note": "机制实验使用合成多语言图文数据；PaLI 等模型权重不默认下载。",
    },
    "capstone": {
        "code": [code("NVlabs/VILA", kind="official_pytorch")],
        "weights": [],
        "weights_note": "Capstone 机制实验使用合成数据闭环；VILA/LLaVA 权重按需自行下载。",
    },
}
