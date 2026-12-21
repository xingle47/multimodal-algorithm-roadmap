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
    "01-transformer": {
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
    "02-resnet": {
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
    "03-vit": {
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
    "04-swin-transformer": {
        "code": [code("microsoft/Swin-Transformer", kind="official_pytorch")],
        "weights": [
            weight("microsoft/swin-tiny-patch4-window7-224", download=True, size_gb=0.32)
        ],
        "weights_note": "",
    },
    "05-clip": {
        "code": [code("openai/CLIP", kind="official_pytorch")],
        "weights": [
            weight("openai/clip-vit-base-patch32", download=True, size_gb=1.69)
        ],
        "weights_note": "",
    },
    "06-blip": {
        "code": [code("salesforce/BLIP", kind="official_pytorch")],
        "weights": [
            weight("Salesforce/blip-image-captioning-base", download=True, size_gb=1.84)
        ],
        "weights_note": "",
    },
    "07-blip-2": {
        "code": [code("salesforce/LAVIS", kind="official_pytorch", dir="LAVIS")],
        "weights": [
            weight("Salesforce/blip2-opt-2.7b", download=False, size_gb=28.39, note="体积大，后续按需拉取")
        ],
        "weights_note": "",
    },
    "08-llava": {
        "code": [code("haotian-liu/LLaVA", kind="official_pytorch")],
        "weights": [
            weight("liuhaotian/llava-v1.5-7b", download=False, size_gb=12.63, note="原版权重可从项目页获取；该目录体积较大，默认不拉取")
        ],
        "weights_note": "",
    },
    "09-llava-1.5": {
        "code": [code("haotian-liu/LLaVA", kind="official_pytorch")],
        "weights": [
            weight("liuhaotian/llava-v1.5-7b", download=False, size_gb=12.63, note="7B 权重约 12.6GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "10-vlm-survey": {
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
    "11-qwen-vl": {
        "code": [code("QwenLM/Qwen-VL", kind="official_pytorch")],
        "weights": [
            weight("Qwen/Qwen-VL-Chat-Int4", download=False, size_gb=9.08, note="官方 Int4 权重约 9GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "12-qwen2-vl": {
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
    "13-qwen2.5-vl": {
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
    "14-qwen3-vl": {
        "code": [code("QwenLM/Qwen3-VL", kind="official_pytorch")],
        "weights": [
            weight("Qwen/Qwen3-VL-2B-Instruct", download=True, size_gb=3.97)
        ],
        "weights_note": "",
    },
    "15-internvl": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL-Chat-V1-5", download=False, size_gb=47.53, note="体积大，默认不拉取")
        ],
        "weights_note": "",
    },
    "16-internvl-1.5": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL-Chat-V1-5", download=False, size_gb=47.53, note="V1-5 权重约 47GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "17-internvl-2.5": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL2_5-1B", download=True, size_gb=1.76)
        ],
        "weights_note": "",
    },
    "18-internvl3": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL3-2B", download=False, size_gb=3.90, note="2B 权重，后续按需拉取")
        ],
        "weights_note": "",
    },
    "19-internvl-3.5": {
        "code": [code("OpenGVLab/InternVL", kind="official_pytorch")],
        "weights": [
            weight("OpenGVLab/InternVL3_5-2B", download=False, size_gb=4.39, note="2B 权重，后续按需拉取")
        ],
        "weights_note": "",
    },
    "20-glm-4.1v-4.5v": {
        "code": [code("zai-org/GLM-V", kind="official_pytorch")],
        "weights": [
            weight("zai-org/GLM-4.1V-9B-Thinking", download=False, size_gb=19.19, note="9B 权重约 19GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "21-minicpm-v": {
        "code": [code("OpenBMB/MiniCPM-V", kind="official_pytorch")],
        "weights": [
            weight("openbmb/MiniCPM-V-2_6", download=False, size_gb=15.10, note="模型卡为 gated，且约 15GB；默认不拉取")
        ],
        "weights_note": "",
    },
    "22-minicpm-v-4.5": {
        "code": [code("OpenBMB/MiniCPM-V", kind="official_pytorch")],
        "weights": [
            weight("openbmb/MiniCPM-V-4_5", download=False, size_gb=16.21, note="8B 权重约 16GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "23-deepseek-vl": {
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
    "24-paligemma": {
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
    "25-seed1.5-vl": {
        "code": [code("ByteDance-Seed/Seed1.5-VL", kind="official_pytorch")],
        "weights": [],
        "weights_note": "官方仓库以样例/API 为主，未发现可直接下载的完整权重；以仓库当前开放范围为准。",
    },
    "26-kimi-vl": {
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
    "27-flamingo": {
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
    "28-siglip": {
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
    "29-imagebind": {
        "code": [code("facebookresearch/ImageBind", kind="official_pytorch")],
        "weights": [],
        "weights_note": "权重通过官方仓库的 download 脚本获取（imagebind_huge.pth），非 Hugging Face; 代码和权重为非商业研究许可。",
    },
    "30-instructblip": {
        "code": [code("salesforce/LAVIS", kind="official_pytorch")],
        "weights": [
            weight("Salesforce/instructblip-vicuna-7b", download=False, size_gb=58.97, note="体积大，默认不拉取"),
            weight("Salesforce/instructblip-flan-t5-xl", download=False, size_gb=29.98, note="体积大，默认不拉取"),
        ],
        "weights_note": "",
    },
    "31-prismatic-vlms": {
        "code": [code("TRI-ML/prismatic-vlms", kind="official_pytorch")],
        "weights": [],
        "weights_note": "权重未自动拉取；官方仓库说明的预训练 checkpoint 需要根据模型卡权限下载。",
    },
    "32-what-matters-vlm": {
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
    "33-cambrian-1": {
        "code": [code("cambrian-mllm/cambrian", kind="official_pytorch")],
        "weights": [
            weight("nyu-visionx/cambrian-phi3-3b", download=False, size_gb=15.25, note="3B 权重约 15GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "34-llava-onevision": {
        "code": [code("LLaVA-VL/LLaVA-NeXT", kind="official_pytorch")],
        "weights": [
            weight("lmms-lab/llava-onevision-qwen2-0.5b-ov", download=True, size_gb=1.68),
            weight("lmms-lab/llava-onevision-qwen2-7b-ov", download=False, size_gb=14.97, note="7B 权重约 15GB，默认不拉取"),
        ],
        "weights_note": "",
    },
    "35-molmo": {
        "code": [code("allenai/molmo", kind="official_pytorch")],
        "weights": [
            weight("allenai/Molmo-7B-D-0924", download=False, size_gb=29.89, note="7B 权重约 30GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "36-florence-2": {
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
    "37-show-o": {
        "code": [code("showlab/Show-o", kind="official_pytorch")],
        "weights": [
            weight("showlab/show-o", download=False, size_gb=5.39, note="统一生成权重约 5GB，后续按需拉取")
        ],
        "weights_note": "",
    },
    "38-janus": {
        "code": [code("deepseek-ai/Janus", kind="official_pytorch")],
        "weights": [
            weight("deepseek-ai/Janus-1.3B", download=False, size_gb=3.90, note="1.3B 权重，后续按需拉取"),
            weight("deepseek-ai/Janus-Pro-1B", download=False, size_gb=3.90, note="Janus-Pro 1B 权重，后续按需拉取"),
        ],
        "weights_note": "",
    },
    "39-qwen2.5-omni": {
        "code": [code("QwenLM/Qwen2.5-Omni", kind="official_pytorch")],
        "weights": [
            weight("Qwen/Qwen2.5-Omni-3B", download=False, size_gb=11.17, note="3B 权重约 11GB，默认不拉取")
        ],
        "weights_note": "",
    },
    "40-colpali": {
        "code": [code("illuin-tech/colpali", kind="official_pytorch")],
        "weights": [
            weight("vidore/colpali-v1.3", download=True, size_gb=0.11)
        ],
        "weights_note": "",
    },
    "41-video-llava": {
        "code": [code("PKU-YuanGroup/Video-LLaVA", kind="official_pytorch")],
        "weights": [
            weight("LanguageBind/Video-LLaVA-7B-hf", download=False, size_gb=13.72, note="7B 权重约 14GB，默认不拉取")
        ],
        "weights_note": "",
    },
}
