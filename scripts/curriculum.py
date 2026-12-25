"""课程分层、路线顺序和目录路径。

课程按学习顺序统一编号 01–75（见 COURSE_NUMBER_BY_SLUG）；
目录为 courses/<group>/<NN>-<slug>/，group 来自课程条目的 group 字段。
顺序由本文件的 STAGES 决定。
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

from course_catalog import COURSES


COURSE_BY_SLUG = {course["slug"]: course for course in COURSES}


STAGES: list[dict] = [
    {
        "key": "p0",
        "title": "P0 · 基础诊断",
        "tier": "required",
        "description": "入学门禁：确认数学、PyTorch、训练和评测没有硬缺口；诊断通过可跳到 L。",
        "slugs": ["p0-diagnostic"],
    },
    {
        "key": "llm",
        "title": "L · LLM 基础",
        "tier": "required",
        "description": "语言侧从 attention 到位置编码、优化器、分布式训练和推理效率，全部是 VLM 的前置。",
        "slugs": [
            "transformer",
            "llm-foundations",
            "llm-position-encoding",
            "llm-training-optimizers",
            "distributed-training",
            "llm-inference-efficiency",
        ],
    },
    {
        "key": "mm-foundations",
        "title": "M1 · 视觉与跨模态基础",
        "tier": "required",
        "description": "视觉自监督、稠密视觉任务、对比对齐、融合结构，以及 BLIP 到 Flamingo 的连接路线。",
        "slugs": [
            "vit",
            "self-supervised-vision",
            "dense-vision",
            "clip",
            "siglip",
            "multimodal-fusion",
            "blip",
            "blip-2",
            "flamingo",
        ],
    },
    {
        "key": "vlm-core",
        "title": "M2 · VLM 架构与训练",
        "tier": "required",
        "description": "从视觉指令微调到设计空间、数据配方和多任务 VLM。",
        "slugs": [
            "llava",
            "llava-1.5",
            "prismatic-vlms",
            "what-matters-vlm",
            "llava-onevision",
        ],
    },
    {
        "key": "data-eval-align",
        "title": "M3 · 数据、评测、对齐与安全",
        "tier": "required",
        "description": "能把模型做出来，也能证明它变好、变得可靠：数据过滤、评测协议、偏好对齐与安全可解释性。",
        "slugs": [
            "multimodal-data",
            "multimodal-evaluation",
            "multimodal-alignment",
            "safety-reliability",
        ],
    },
    {
        "key": "generation",
        "title": "G · 生成模型（选修）",
        "tier": "elective",
        "description": "扩散、可控图像编辑、VQ/自回归、flow matching/DiT 与统一理解生成。",
        "slugs": [
            "diffusion-models",
            "image-editing",
            "vq-autoregressive-generation",
            "flow-matching-dit",
            "florence-2",
            "show-o",
            "janus",
        ],
    },
    {
        "key": "audio",
        "title": "A · 音频与语音（选修）",
        "tier": "elective",
        "description": "语音识别、TTS/音频生成、音频-语言模型与全模态语音对话。",
        "slugs": [
            "speech-recognition",
            "speech-audio-generation",
            "audio-language-models",
            "qwen2.5-omni",
        ],
    },
    {
        "key": "video",
        "title": "V · 视频（选修）",
        "tier": "elective",
        "description": "视频时序建模、视频生成/世界模型、长视频 token 压缩与视频 VLM。",
        "slugs": [
            "video-temporal-modeling",
            "video-generation",
            "video-llava",
            "long-video-understanding",
        ],
    },
    {
        "key": "retrieval-doc",
        "title": "R · 检索与文档（选修）",
        "tier": "elective",
        "description": "检索/RAG、late interaction 与 OCR/文档理解。",
        "slugs": [
            "multimodal-retrieval",
            "colpali",
            "ocr-document-understanding",
        ],
    },
    {
        "key": "embodied-agent",
        "title": "E · 3D、具身与 Agent（选修）",
        "tier": "elective",
        "description": "3D 视觉与生成、VLA、GUI Agent 和多模态工具调用，靠近真实世界的路线。",
        "slugs": [
            "3d-vision",
            "3d-generation-sim",
            "embodied-vla",
            "gui-agent",
            "multimodal-agent",
        ],
    },
    {
        "key": "reasoning",
        "title": "T · 多模态推理（选修）",
        "tier": "elective",
        "description": "视觉搜索、CoT、自洽投票与测试时扩展。",
        "slugs": ["multimodal-reasoning"],
    },
    {
        "key": "systems",
        "title": "S · 系统与部署（选修）",
        "tier": "elective",
        "description": "VLM 服务、KV cache、continuous batching、视觉 token 预算与部署评测。",
        "slugs": ["vlm-deployment"],
    },
    {
        "key": "domain",
        "title": "D · 领域与多语言（选修）",
        "tier": "elective",
        "description": "垂直领域适配、跨语言迁移、领域数据和评测。",
        "slugs": ["domain-multilingual"],
    },
    {
        "key": "capstone",
        "title": "P · 综合项目（选修）",
        "tier": "elective",
        "description": "把数据、模型、训练、评测和部署串成可复现的端到端项目。",
        "slugs": ["capstone"],
    },
    {
        "key": "case-library",
        "title": "C · 模型家族与专题案例库",
        "tier": "case",
        "description": "宽覆盖的参考案例：按需要读，不要求逐篇精读，也不进入必做进度。",
        "slugs": [
            "resnet",
            "swin-transformer",
            "vlm-survey",
            "qwen-vl",
            "qwen2-vl",
            "qwen2.5-vl",
            "qwen3-vl",
            "internvl",
            "internvl-1.5",
            "internvl-2.5",
            "internvl3",
            "internvl-3.5",
            "glm-4.1v-4.5v",
            "minicpm-v",
            "minicpm-v-4.5",
            "deepseek-vl",
            "paligemma",
            "seed1.5-vl",
            "kimi-vl",
            "imagebind",
            "instructblip",
            "cambrian-1",
            "molmo",
        ],
    },
]


STAGE_BY_SLUG: dict[str, dict] = {}
for _stage in STAGES:
    for _slug in _stage["slugs"]:
        if _slug in STAGE_BY_SLUG:
            raise ValueError(f"课程在多个阶段重复：{_slug}")
        STAGE_BY_SLUG[_slug] = _stage

# 任何课程忘记归类时直接报错，避免新增课程静默消失。
_unassigned = sorted(set(COURSE_BY_SLUG) - set(STAGE_BY_SLUG))
if _unassigned:
    raise ValueError(f"以下课程未归类到任何阶段：{_unassigned}")

_unknown = sorted(set(STAGE_BY_SLUG) - set(COURSE_BY_SLUG))
if _unknown:
    raise ValueError(f"阶段配置引用了不存在的课程：{_unknown}")

ROUTE_ORDER: list[str] = [slug for stage in STAGES for slug in stage["slugs"]]
ORDERED_COURSES: list[dict] = [COURSE_BY_SLUG[slug] for slug in ROUTE_ORDER]

TIER_LABELS = {
    "required": "必修",
    "elective": "选修",
    "case": "案例库",
}
TIER_ORDER = {"required": 0, "elective": 1, "case": 2}

# 全局编号 01-75 按学习顺序排列；目录位置由 group 决定。
COURSE_NUMBER_BY_SLUG: dict[str, str] = {
    slug: f"{index:02d}" for index, slug in enumerate(ROUTE_ORDER, start=1)
}
COURSE_GROUP_BY_SLUG: dict[str, str] = {course["slug"]: course["group"] for course in ORDERED_COURSES}
GROUP_LABELS: dict[str, str] = {
    "required/01-basic-diagnostics": "必修 · P0 基础诊断",
    "required/02-llm-basics": "必修 · L LLM 基础",
    "required/03-vision-multimodal": "必修 · M1 视觉与跨模态基础",
    "required/04-vlm-training": "必修 · M2 VLM 架构与训练",
    "required/05-data-eval-align-safety": "必修 · M3 数据、评测、对齐与安全",
    "electives/01-generation": "选修 · G 生成模型",
    "electives/02-audio": "选修 · A 音频与语音",
    "electives/03-video": "选修 · V 视频",
    "electives/04-retrieval-doc": "选修 · R 检索与文档",
    "electives/05-3d-embodied-agent": "选修 · E 3D、具身与 Agent",
    "electives/06-reasoning": "选修 · T 多模态推理",
    "electives/07-systems": "选修 · S 系统与部署",
    "electives/08-domain": "选修 · D 领域与多语言",
    "electives/09-capstone": "选修 · P 综合项目",
    "case-library/01-vision-backbones": "案例库 · 视觉骨干",
    "case-library/02-vlm-families": "案例库 · VLM 模型家族",
    "case-library/03-methods": "案例库 · 方法与专题",
}
_TIER_GROUP_PREFIX = {
    "required": "required/",
    "elective": "electives/",
    "case": "case-library/",
}
for _course in ORDERED_COURSES:
    _group = _course.get("group")
    if not _group:
        raise ValueError(f"课程缺少 group 字段：{_course['slug']}")
    _tier = STAGE_BY_SLUG[_course["slug"]]["tier"]
    if not _group.startswith(_TIER_GROUP_PREFIX[_tier]):
        raise ValueError(f"课程 {_course['slug']} 的 group={_group} 与 tier={_tier} 不匹配")
    if _group not in GROUP_LABELS:
        raise ValueError(f"未登记的 group 标签：{_group}")


def _slug_of(course_or_slug: str | dict) -> str:
    return course_or_slug if isinstance(course_or_slug, str) else course_or_slug["slug"]


def stage_of(course_or_slug: str | dict) -> dict:
    return STAGE_BY_SLUG[_slug_of(course_or_slug)]


def tier_of(course_or_slug: str | dict) -> str:
    return stage_of(course_or_slug)["tier"]


def course_code(course: str | dict) -> str:
    """全局两位编号（01-75），按学习顺序。"""
    return COURSE_NUMBER_BY_SLUG[_slug_of(course)]


def course_dirname(course_or_slug: str | dict) -> str:
    slug = _slug_of(course_or_slug)
    return f"{course_code(slug)}-{slug}"


def course_rel(course_or_slug: str | dict) -> str:
    """相对 courses/ 的目录路径，例如 required/02-llm-basics/02-transformer。"""
    slug = _slug_of(course_or_slug)
    return f"{COURSE_GROUP_BY_SLUG[slug]}/{course_dirname(slug)}"


def course_route(course_or_slug: str | dict) -> str:
    """相对仓库根目录的目录路径，例如 courses/required/02-llm-basics/02-transformer。"""
    return f"courses/{course_rel(course_or_slug)}"


def group_label(group: str) -> str:
    return GROUP_LABELS.get(group, group)


def course_label(course: dict) -> str:
    return f"{course_code(course)} · {course['topic']}"


def stage_courses(stage: dict) -> list[dict]:
    return [COURSE_BY_SLUG[slug] for slug in stage["slugs"]]


def required_courses() -> list[dict]:
    return [c for c in ORDERED_COURSES if tier_of(c) == "required"]


def elective_courses() -> list[dict]:
    return [c for c in ORDERED_COURSES if tier_of(c) == "elective"]


def case_courses() -> list[dict]:
    return [c for c in ORDERED_COURSES if tier_of(c) == "case"]


def prerequisites_text(course: dict) -> str:
    prereq = course.get("prereq") or []
    if not prereq:
        return "无"
    labels = []
    for slug in prereq:
        item = COURSE_BY_SLUG.get(slug)
        labels.append(course_label(item) if item else slug)
    return "、".join(labels)


def counts_by_tier() -> dict[str, int]:
    counts: dict[str, int] = OrderedDict()
    for tier in ("required", "elective", "case"):
        counts[tier] = sum(1 for c in ORDERED_COURSES if tier_of(c) == tier)
    return counts


def iter_stage_courses() -> Iterable[tuple[dict, list[dict]]]:
    for stage in STAGES:
        yield stage, stage_courses(stage)


__all__ = [
    "COURSE_BY_SLUG",
    "COURSE_GROUP_BY_SLUG",
    "COURSE_NUMBER_BY_SLUG",
    "GROUP_LABELS",
    "ORDERED_COURSES",
    "ROUTE_ORDER",
    "STAGES",
    "TIER_LABELS",
    "TIER_ORDER",
    "case_courses",
    "counts_by_tier",
    "course_code",
    "course_dirname",
    "course_label",
    "course_rel",
    "course_route",
    "elective_courses",
    "group_label",
    "iter_stage_courses",
    "prerequisites_text",
    "required_courses",
    "stage_courses",
    "stage_of",
    "tier_of",
]
