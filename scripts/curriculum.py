"""课程分层、路线顺序和进度视图。

旧目录名保持不动（01-... 到 41-...），新课程使用语义化 slug。
课程编号使用显式 code；路线顺序由本文件的 STAGES 决定。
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
        "description": "语言侧从 attention 到位置编码、优化器和推理效率，全部是 VLM 的前置。",
        "slugs": [
            "01-transformer",
            "llm-foundations",
            "llm-position-encoding",
            "llm-training-optimizers",
            "llm-inference-efficiency",
        ],
    },
    {
        "key": "mm-foundations",
        "title": "M1 · 视觉与跨模态基础",
        "tier": "required",
        "description": "视觉自监督、对比对齐、融合结构，以及 BLIP 到 Flamingo 的连接路线。",
        "slugs": [
            "03-vit",
            "self-supervised-vision",
            "05-clip",
            "28-siglip",
            "multimodal-fusion",
            "06-blip",
            "07-blip-2",
            "27-flamingo",
        ],
    },
    {
        "key": "vlm-core",
        "title": "M2 · VLM 架构与训练",
        "tier": "required",
        "description": "从视觉指令微调到设计空间、数据配方和多任务 VLM。",
        "slugs": [
            "08-llava",
            "09-llava-1.5",
            "31-prismatic-vlms",
            "32-what-matters-vlm",
            "34-llava-onevision",
        ],
    },
    {
        "key": "data-eval-align",
        "title": "M3 · 数据、评测与对齐",
        "tier": "required",
        "description": "能把模型做出来，也能证明它变好了：数据过滤、评测协议和偏好对齐。",
        "slugs": [
            "multimodal-data",
            "multimodal-evaluation",
            "multimodal-alignment",
        ],
    },
    {
        "key": "generation",
        "title": "G · 生成模型（选修）",
        "tier": "elective",
        "description": "扩散、VQ/自回归、flow matching/DiT 与统一理解生成。",
        "slugs": [
            "diffusion-models",
            "vq-autoregressive-generation",
            "flow-matching-dit",
            "36-florence-2",
            "37-show-o",
            "38-janus",
        ],
    },
    {
        "key": "audio",
        "title": "A · 音频与语音（选修）",
        "tier": "elective",
        "description": "语音识别、音频-语言模型与全模态语音对话。",
        "slugs": [
            "speech-recognition",
            "audio-language-models",
            "39-qwen2.5-omni",
        ],
    },
    {
        "key": "video",
        "title": "V · 视频（选修）",
        "tier": "elective",
        "description": "视频时序建模、长视频 token 压缩与视频 VLM。",
        "slugs": [
            "video-temporal-modeling",
            "long-video-understanding",
            "41-video-llava",
        ],
    },
    {
        "key": "retrieval-doc",
        "title": "R · 检索与文档（选修）",
        "tier": "elective",
        "description": "检索/RAG、late interaction 与 OCR/文档理解。",
        "slugs": [
            "multimodal-retrieval",
            "40-colpali",
            "ocr-document-understanding",
        ],
    },
    {
        "key": "embodied-agent",
        "title": "E · 3D、具身与 Agent（选修）",
        "tier": "elective",
        "description": "3D 视觉、VLA 和 GUI Agent 三条靠近真实世界的路线。",
        "slugs": [
            "3d-vision",
            "embodied-vla",
            "gui-agent",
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
        "key": "case-library",
        "title": "C · 模型家族与专题案例库",
        "tier": "case",
        "description": "宽覆盖的参考案例：按需要读，不要求逐篇精读，也不进入必做进度。",
        "slugs": [
            "02-resnet",
            "04-swin-transformer",
            "10-vlm-survey",
            "11-qwen-vl",
            "12-qwen2-vl",
            "13-qwen2.5-vl",
            "14-qwen3-vl",
            "15-internvl",
            "16-internvl-1.5",
            "17-internvl-2.5",
            "18-internvl3",
            "19-internvl-3.5",
            "20-glm-4.1v-4.5v",
            "21-minicpm-v",
            "22-minicpm-v-4.5",
            "23-deepseek-vl",
            "24-paligemma",
            "25-seed1.5-vl",
            "26-kimi-vl",
            "29-imagebind",
            "30-instructblip",
            "33-cambrian-1",
            "35-molmo",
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


def stage_of(course_or_slug: str | dict) -> dict:
    slug = course_or_slug if isinstance(course_or_slug, str) else course_or_slug["slug"]
    return STAGE_BY_SLUG[slug]


def tier_of(course_or_slug: str | dict) -> str:
    return stage_of(course_or_slug)["tier"]


def course_code(course: dict) -> str:
    if course.get("code"):
        return str(course["code"])
    return course["slug"].split("-", 1)[0]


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
    "ORDERED_COURSES",
    "ROUTE_ORDER",
    "STAGES",
    "TIER_LABELS",
    "TIER_ORDER",
    "case_courses",
    "counts_by_tier",
    "course_code",
    "course_label",
    "elective_courses",
    "iter_stage_courses",
    "prerequisites_text",
    "required_courses",
    "stage_courses",
    "stage_of",
    "tier_of",
]
