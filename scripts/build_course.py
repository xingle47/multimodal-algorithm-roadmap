"""根据课程元数据生成课程 README、索引和进度表。

用法：
    python scripts/build_course.py

生成内容：
- 每门课 README.md（内嵌 lecture.md 与 paper/README.md）；
- courses/README.md、根 README.md、PROGRESS.md。

分层、必修/选修、阶段描述由 scripts/curriculum.py 决定。
"""

from __future__ import annotations

from pathlib import Path
import posixpath
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from course_catalog import COURSES  # noqa: E402
from curriculum import (  # noqa: E402
    ORDERED_COURSES,
    STAGES,
    TIER_LABELS,
    case_courses,
    counts_by_tier,
    course_code,
    course_label,
    course_rel,
    course_route,
    elective_courses,
    group_label,
    iter_stage_courses,
    prerequisites_text,
    required_courses,
    stage_of,
    tier_of,
)

ROOT = Path(__file__).resolve().parents[1]
COURSE_DIR = ROOT / "courses"


def link_text(label: str, url: str) -> str:
    return f"[{label}]({url})"


def relative_link(from_dir: str, to_path: str) -> str:
    return posixpath.relpath(to_path, from_dir)


def demote_headings(text: str) -> str:
    """Demote Markdown headings by one level when embedding."""
    lines: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("#"):
            line = "#" + line
        lines.append(line)
    return chr(10).join(lines)


def render_course(index: int, course: dict) -> str:
    slug = course["slug"]
    title = course["title"]
    arxiv = course["arxiv"]
    stage = stage_of(course)
    tier = tier_of(course)
    prev_course = ORDERED_COURSES[index - 1] if index > 0 else None
    next_course = ORDERED_COURSES[index + 1] if index + 1 < len(ORDERED_COURSES) else None
    directory = ROOT / course_route(course)
    course_dir = course_route(course)
    lecture_body = ""
    lecture_path = directory / "lecture.md"
    if lecture_path.exists():
        lecture_lines = lecture_path.read_text(encoding="utf-8").strip().splitlines()
        if lecture_lines and lecture_lines[0].startswith("# "):
            lecture_lines = lecture_lines[1:]
        lecture_body = "\n".join(lecture_lines).strip()

    paper_body = ""
    paper_path = directory / "paper" / "README.md"
    if paper_path.exists():
        paper_lines = paper_path.read_text(encoding="utf-8").strip().splitlines()
        if paper_lines and paper_lines[0].startswith("# "):
            paper_lines = paper_lines[1:]
        paper_body = chr(10).join(paper_lines).strip()

    lines: list[str] = []
    lines.append(f"# {course_code(course)} · {course['topic']}")
    lines.append("")
    lines.append(
        f"> {stage['title']}　｜　{TIER_LABELS[tier]}　｜　主论文：**{title}**"
    )
    lines.append("")
    if course.get("note"):
        lines.append(f"> **提示**：{course['note']}")
        lines.append("")

    lines.append("## 先修")
    lines.append("")
    lines.append(prerequisites_text(course))
    lines.append("")
    if tier != "required":
        lines.append("主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。")
        lines.append("")

    materials: list[tuple[str, str]] = []
    for relative, label in (
        ("lecture.md", "知识点与原理讲解（先读）"),
        ("impl/README.md", "机制实验说明（原理与数据流）"),
        ("impl/diagnostic.py", "基础诊断脚本（先跑）"),
        ("impl/core.py", "PyTorch 机制实现（逐行注释）"),
        ("impl/run.py", "可复跑机制实验"),
        ("impl/results.md", "机制实验运行结果"),
        ("code", "本地参考代码"),
        ("code/SOURCES.md", "参考代码来源与许可"),
        ("paper/README.md", "原始论文详解"),
    ):
        if (directory / relative).exists():
            materials.append((relative, label))
    if materials:
        lines.append("## 学习入口")
        lines.append("")
        for relative, label in materials:
            lines.append(f"- [{label}]({relative})")
        lines.append("")

    lines.append("## 为什么读它")
    lines.append("")
    lines.append(course["why"])
    lines.append("")
    if lecture_body:
        lines.append("## 知识点与原理讲解")
        lines.append("")
        lines.append("> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。")
        lines.append("")
        lines.append(lecture_body)
        lines.append("")
    if paper_body:
        lines.append("## 原始论文详解")
        lines.append("")
        lines.append("> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。")
        lines.append("")
        lines.append(demote_headings(paper_body))
        lines.append("")
    else:
        lines.append("## 原始论文")
        lines.append("")
        lines.append(f"- **标题**：{title}")
        lines.append(f"- **作者**：{course['authors']}")
        lines.append(f"- **发表**：{course['venue']}（{course['year']}）")
        lines.append(f"- **arXiv**：{link_text('abs/' + arxiv, 'https://arxiv.org/abs/' + arxiv)}")
        lines.append(f"- **PDF**：{link_text('arxiv.org/pdf/' + arxiv, 'https://arxiv.org/pdf/' + arxiv)}")
        lines.append("")

    readings = course.get("readings") or []
    if readings:
        lines.append("## 扩展论文")
        lines.append("")
        for label, url in readings:
            lines.append(f"- {link_text(label, url)}")
        lines.append("")

    lines.append("## 官方资源")
    lines.append("")
    if course["official"]:
        for label, url in course["official"]:
            lines.append(f"- {link_text(label, url)}")
    else:
        lines.append("- 这个主题没有独立官方代码仓库；以原始论文、官方模型仓库和下面的课程资料为主。")
    lines.append("")
    lines.append("## 学习仓库与补充资料")
    lines.append("")
    for label, url in course["learning"]:
        lines.append(f"- {link_text(label, url)}")
    lines.append("")
    lines.append("## 读完要能回答")
    lines.append("")
    for number, question in enumerate(course["questions"], start=1):
        lines.append(f"{number}. {question}")
    lines.append("")
    lines.append("## 机制实验（本地可跑）")
    lines.append("")
    lines.append(course["practice"])
    lines.append("")
    if course.get("real_practice"):
        lines.append("## 真实任务（作品集）")
        lines.append("")
        lines.append(course["real_practice"])
        lines.append("")
    lines.append("## 完成标准")
    lines.append("")
    criteria = course.get("criteria") or [
        "能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结",
        "完成本课机制实现或诊断，留下可复跑的命令、测试或日志",
        "完成机制实验，至少做一个消融/对照，并保存一个失败样例",
        "做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐",
        "写下 1 个仍未解决的问题和 1 个可迁移到项目的点",
    ]
    for item in criteria:
        lines.append(f"- [ ] {item}")
    lines.append("")
    lines.append("## 导航")
    lines.append("")
    nav: list[str] = [
        f"[返回课程总览]({relative_link(course_dir, 'courses/README.md')})",
        f"[学习进度]({relative_link(course_dir, 'PROGRESS.md')})",
    ]
    if prev_course:
        nav.append(
            f"[← 上一站：{course_label(prev_course)}]"
            f"({relative_link(course_dir, course_route(prev_course) + '/README.md')})"
        )
    if next_course:
        nav.append(
            f"[下一站：{course_label(next_course)} →]"
            f"({relative_link(course_dir, course_route(next_course) + '/README.md')})"
        )
    lines.append(" · ".join(nav))
    lines.append("")
    return "\n".join(lines)





def stage_count_text(stage: dict) -> str:
    tier = TIER_LABELS[stage["tier"]]
    return f"{len(stage['slugs'])} 门 · {tier}"


def render_route_table() -> list[str]:
    lines = [
        "| 阶段 | 定位 | 课程 |",
        "|---|---|---|",
    ]
    for stage in STAGES:
        names = "、".join(
            f"`{course_code(ORDERED_COURSES[[c['slug'] for c in ORDERED_COURSES].index(slug)])}` {ORDERED_COURSES[[c['slug'] for c in ORDERED_COURSES].index(slug)]['topic']}"
            for slug in stage["slugs"]
        )
        lines.append(f"| {stage['title']} | {TIER_LABELS[stage['tier']]} | {names} |")
    lines.append("")
    return lines


def render_courses_index() -> str:
    counts = counts_by_tier()
    lines: list[str] = [
        "# 课程总览",
        "",
        f"共 {len(ORDERED_COURSES)} 个主题：**{counts['required']} 门必修**、**{counts['elective']} 门选修**、**{counts['case']} 门案例库**。",
        "",
        "## 怎么读",
        "",
        "1. **先诊断**：先完成第 01 课（基础诊断）。诊断通过就直接进入第 02 课；不通过先按 [foundations.md](../docs/foundations.md) 补最短路径，不要开始背模型名。",
        "2. **再走主线**：按第 02–22 课顺序走完必修主线（LLM 基础 → 视觉与跨模态基础 → VLM 架构与训练 → 数据、评测与对齐）。每门课先读课程 README 的“知识点与原理讲解”和“原始论文详解”，再做机制实验。",
        "3. **最后选方向**：第 26–52 课是选修方向（G 生成、A 音频、V 视频、R 检索与文档、E 3D/具身/Agent、T 推理、S 系统与部署、D 领域与多语言、P 综合项目）。完成主线后，先选 1-2 个方向；不要同时开始全部方向。",
        "4. **案例库按需读**：第 53–75 课是模型家族与专题，不是必修清单，也没有进度要求。面试前按目标岗位挑 2-3 篇精读。",
        "5. **评测基准默认不单独建课**：MMMU、MathVista、HallusionBench、MMBench、POPE 的统一入口仍见 [`docs/benchmarks.md`](../docs/benchmarks.md)，实验部分归入第 23 课（多模态评测）。",
        "",
        "每门课的完成标准不是“看过”，而是：能讲清论文、跑通机制实验、做一次真实任务并留下指标/失败分析。",
        "",
        "## 阶段路线",
        "",
        "| 阶段 | 性质 | 数量 | 目标 |",
        "|---|---|---|---|",
    ]
    for stage in STAGES:
        lines.append(
            f"| {stage['title']} | {TIER_LABELS[stage['tier']]} | {len(stage['slugs'])} | {stage['description']} |"
        )
    lines.append("")
    lines.append("## 课程地图")
    lines.append("")
    for stage, courses in iter_stage_courses():
        lines.append(f"### {stage['title']}")
        lines.append("")
        lines.append(stage["description"])
        lines.append("")
        current_group = None
        for course in courses:
            if stage["tier"] == "case" and course["group"] != current_group:
                current_group = course["group"]
                lines.append(f"**{group_label(current_group)}**")
                lines.append("")
            code = course_code(course)
            lines.append(
                f"- [`{code} · {course['topic']}`]({course_rel(course)}/README.md) — {course['title']}"
            )
        lines.append("")
    lines.append("## 必做与选修")
    lines.append("")
    lines.append(
        f"- 必修主线：第 {course_code(required_courses()[0])}–{course_code(required_courses()[-1])} 课，"
        f"共 {counts['required']} 门（P0 / L / M1 / M2 / M3）"
    )
    lines.append(
        f"- 方向选修：第 {course_code(elective_courses()[0])}–{course_code(elective_courses()[-1])} 课，"
        f"共 {counts['elective']} 门（G 生成、A 音频、V 视频、R 检索与文档、E 3D/具身/Agent、T 推理、S 系统与部署、D 领域与多语言、P 综合项目）"
    )
    lines.append(
        f"- 案例库：第 {course_code(case_courses()[0])}–{course_code(case_courses()[-1])} 课，"
        f"共 {counts['case']} 门（按需阅读）"
    )
    lines.append("")
    lines.append("返回 [根目录 README](../README.md) · 查看 [学习进度](../PROGRESS.md)。")
    lines.append("")
    return "\n".join(lines)


def render_progress_table(courses: list[dict]) -> list[str]:
    lines = [
        "| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 |",
        "|---|---|---|---|---|",
    ]
    for course in courses:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"[{course_code(course)} · {course['topic']}](courses/{course_rel(course)}/README.md)",
                    "[ ]",
                    "[ ]",
                    "[ ]",
                    "[ ]",
                ]
            )
            + " |"
        )
    lines.append("")
    return lines


def render_progress() -> str:
    counts = counts_by_tier()
    lines: list[str] = [
        "# 学习进度",
        "",
        "把 `[ ]` 改成 `[x]`。每周更新一次即可；**不要为了勾满而跳过实践，也不要按案例库数量制造焦虑**。",
        "",
        "## 怎么看这张表",
        "",
        "- **论文**：先读本课 `paper/README.md` 的原始论文详解，能回答本课 README 的问题，并写出 5 句总结。",
        "- **原理**：读完本课 `lecture.md` 的知识点与原理讲解，能合上复述核心公式与结构。",
        "- **机制实现**：跑通本课 `impl` 或诊断，且能解释关键张量和公式。",
        "- **真实实验**：完成 `real_practice` 中的数据/模型/评测闭环，留下命令、日志和指标。",
        "- **消融/失败分析**：至少改变一个变量做对照，保存一个失败样例。",
        "",
        f"当前共 {len(ORDERED_COURSES)} 门：必修 {counts['required']}、选修 {counts['elective']}、案例库 {counts['case']}。"
        "必修完成后再进入选修；案例库不设进度。",
        "",
        "## 必修主线",
        "",
    ]
    for stage in STAGES:
        if stage["tier"] != "required":
            continue
        courses = [ORDERED_COURSES[[c["slug"] for c in ORDERED_COURSES].index(slug)] for slug in stage["slugs"]]
        lines.append(f"### {stage['title']}")
        lines.append("")
        lines.append(stage["description"])
        lines.append("")
        lines.extend(render_progress_table(courses))

    lines.extend(
        [
            "## 方向选修（至少选一个方向）",
            "",
            "选修不需要全做。先选择你的目标方向，完成该方向前两门，再决定是否扩展。",
            "",
        ]
    )
    for stage in STAGES:
        if stage["tier"] != "elective":
            continue
        courses = [ORDERED_COURSES[[c["slug"] for c in ORDERED_COURSES].index(slug)] for slug in stage["slugs"]]
        lines.append(f"### {stage['title']}")
        lines.append("")
        lines.append(stage["description"])
        lines.append("")
        lines.extend(render_progress_table(courses))

    lines.extend(
        [
            "## 案例库（不设进度）",
            "",
            "这些是对照和检索入口，不是必须完成的 23 个任务。按岗位选择 2-3 篇精读即可。",
            "",
        ]
    )
    for course in case_courses():
        lines.append(f"- [{course_code(course)} · {course['topic']}](courses/{course_rel(course)}/README.md) — {course['title']}")
    lines.append("")
    return "\n".join(lines)


def render_root() -> str:
    counts = counts_by_tier()
    lines: list[str] = [
        "# 多模态算法学习路线（VLM + 全模态选修）",
        "",
        "面向多模态 / 视觉语言算法岗的学习仓库。**先补基础，再走 VLM 主线，最后按方向扩展生成、音频、视频、3D、具身和 GUI Agent。**",
        "",
        "> 适合有后端工程经验、数学和机器学习基础需要边做边补的人。目标不是背完 64 个课题，而是能读论文、做对照实验、评测模型、解释失败，并把它整理成能讲清楚的项目。",
        "",
        "本机硬件：**RTX 5090 32GB**。所有实践按单卡显存设计，机制实验可在 CPU/GPU 运行，真实任务再按权重预算选择。",
        "",
        "## 先看这里",
        "",
        f"- 共 **{len(ORDERED_COURSES)}** 个主题：**{counts['required']} 门必修**、**{counts['elective']} 门选修**、**{counts['case']} 门案例库**。",
        "- **必修**是第 01–25 课（基础诊断 → LLM 基础 → 视觉与跨模态基础 → VLM 架构与训练 → 数据、评测与对齐）；不要跳级刷模型版本。",
        "- **选修**是第 26–52 课（G 生成、A 音频、V 视频、R 检索与文档、E 3D/具身/Agent、T 推理、S 系统与部署、D 领域与多语言、P 综合项目）；完成主线后先选 1-2 个方向，不要一次铺开所有模态。",
        "- **案例库**是第 53–75 课（模型家族与专题），按需阅读，不进入进度，不要求逐篇精读。",
        f"- 第一阶段先做 [第 01 课 · 基础诊断]({course_route('p0-diagnostic')}/README.md)；没有通过诊断就先补基础，不必急着读论文。",
        "",
        "## 快速开始",
        "",
        "1. 按 [RTX 5090 本地环境](docs/rtx5090-setup.md) 配置 WSL2 / PyTorch / 推理环境。",
        "2. 跑 `python scripts/prepare_datasets.py`，准备 Tiny Shakespeare、CIFAR-10 子集等本地小数据。",
        "3. 打开 [课程总览](courses/README.md) 和 [学习路线](docs/learning-path.md)，按阶段前进。",
        "4. 每门课先读课程 README 的“知识点与原理讲解”（源文件 `lecture.md`），再看 `impl/README.md`，跑 `impl/run.py`（第 01 课是 `impl/diagnostic.py`），最后读论文和官方参考代码。",
        "5. 每门课必须完成 `real_practice` 中的真实任务或在自己的项目里做等价实验，然后把证据、命令和指标整理进项目记录，并更新 [学习进度](PROGRESS.md)。",
        "",
        "## 路线概览",
        "",
        "| 阶段 | 性质 | 数量 | 目标 |",
        "|---|---|---|---|",
    ]
    for stage in STAGES:
        lines.append(
            f"| {stage['title']} | {TIER_LABELS[stage['tier']]} | {len(stage['slugs'])} | {stage['description']} |"
        )
    lines.extend(
        [
            "",
            "详细阶段顺序、建议周数和每阶段出口标准见 [docs/learning-path.md](docs/learning-path.md)。",
            "",
            "## 必做主线",
            "",
            "1. **P0（第 01 课）**：基础诊断。数学、PyTorch、attention、优化和评测，不会的按 [docs/foundations.md](docs/foundations.md) 补；全过则跳过。",
            "2. **L（第 02–06 课）**：Transformer → LLM 组件（Tokenizer / RMSNorm / SwiGLU / 解码）→ 位置编码 → 优化器与训练工程 → 推理效率。",
            "3. **M1（第 07–14 课）**：ViT → 视觉自监督 → CLIP → SigLIP → 多模态融合 → BLIP / BLIP-2 → Flamingo。",
            "4. **M2（第 15–19 课）**：LLaVA → LLaVA-1.5 → 设计空间（Prismatic / What matters）→ LLaVA-OneVision。",
            "5. **M3（第 20–22 课）**：多模态数据 → 评测 → 对齐（DPO / RLHF / GRPO）。",
            "",
            "主线的出口不是“读完”，而是至少完成两个可展示的实验：一个 CLIP/SigLIP 或融合机制的对照实验，一个 3B-7B VLM 的数据/微调/评测闭环。",
            "",
            "## 选修方向",
            "",
            "- **G 生成模型（第 26–32 课）**：DDPM/DDIM → 可控图像编辑 → VQ-VAE/离散 token → Flow Matching/DiT → Florence-2 / Show-o / Janus。",
            "- **A 音频与语音（第 33–36 课）**：Mel/STFT → Whisper 与 wav2vec → Tacotron/TTS → CLAP/Audio LMs → Qwen2.5-Omni。",
            "- **V 视频（第 37–40 课）**：视频时序建模 → 视频生成 → Video-LLaVA → 长视频 token 压缩。",
            "- **R 检索与文档（第 41–43 课）**：DPR/ColBERT → ColPali → OCR-free 文档理解。",
            "- **E 3D、具身与 Agent（第 44–48 课）**：NeRF/3DGS → DreamFusion/SDS → OpenVLA/RT-2 → GUI grounding 与 OSWorld → 多模态 Agent。",
            "- **T 推理（第 49 课）**：V*、视觉搜索、CoT、自洽投票和测试时扩展。",
            "- **S 系统与部署（第 50 课）**：KV cache/PagedAttention、continuous batching、视觉 token 预算与吞吐—延迟。",
            "- **D 领域与多语言（第 51 课）**：垂直领域适配、合成多语言迁移与领域评测。",
            "- **P 综合项目（第 52 课）**：Capstone 端到端闭环（数据、训练、评测、部署与报告）。",
            "",
            "## 每门课的固定流程",
            "",
            "1. 先读课程 README 的“知识点与原理讲解”（`lecture.md`）和“原始论文详解”（`paper/README.md`），能合上复述核心问题、公式与数据流。",
            "2. 看本课 `impl/README.md`，把数据和张量流画出来。",
            "3. 跑 `impl/run.py` 或 `impl/diagnostic.py`，对照 `impl/results.md` 复现一次。",
            "4. 读论文和扩展论文，把公式、实现、实验三者对齐。",
            "5. 读 `code/` 的本地参考实现，写清它和论文/实现的差异。",
            "6. 做 `real_practice`：真实数据、基线、指标、显存/延迟、失败样例，一个都不能少。",
            "",
            "## 参考源码、权重与论文",
            "",
            "- 每门课 `code/` 包含官方/社区参考代码或本仓库的离线参考实现；来源、上游链接与许可见 `code/SOURCES.md`。",
            "- 源码快照会裁剪图片、视频、PDF、权重和大体积数据文件；`weights/` 与 `paper/*.pdf` 只保存在本地。",
            "- 本地状态和上游链接：[docs/assets.md](docs/assets.md)。",
            "- 当前环境无法访问 GitHub 时，先用 `impl/` 的离线机制实现和 `code/SOURCES.md` 中的上游链接学习；网络恢复后运行 `python scripts/fetch_assets.py --only <slug> --code --papers` 补抓。",
            "",
            "## 目录结构",
            "",
            "```text",
            ".",
            "├── README.md                  # 总览",
            "├── PROGRESS.md                # 分层学习进度",
            "├── requirements.txt           # 实验依赖",
            "├── data/                      # 本地小数据与缓存（gitignore）",
            "├── courses/",
            "│   ├── required/              # 必修主线（第 01–25 课）",
            "│   │   ├── 01-basic-diagnostics/",
            "│   │   ├── 02-llm-basics/",
            "│   │   ├── 03-vision-multimodal/",
            "│   │   ├── 04-vlm-training/",
            "│   │   └── 05-data-eval-align/",
            "│   ├── electives/             # 方向选修（第 26–52 课）",
            "│   │   ├── 01-generation/",
            "│   │   ├── 02-audio/",
            "│   │   ├── 03-video/",
            "│   │   ├── 04-retrieval-doc/",
            "│   │   ├── 05-3d-embodied-agent/",
            "│   │   └── 06-reasoning/",
            "│   └── case-library/          # 案例库（第 53–75 课）",
            "│       ├── 01-vision-backbones/",
            "│       ├── 02-vlm-families/",
            "│       └── 03-methods/",
            "│   # 课程目录格式：<类型>/<NN>-<slug>/，例如 required/02-llm-basics/02-transformer/",
            "├── docs/",
            "│   ├── learning-path.md       # 阶段路线、周数和出口标准",
            "│   ├── foundations.md         # P0 诊断与补课清单",
            "│   ├── rtx5090-setup.md       # 本地环境与显存规划",
            "│   ├── paper-reading.md       # 论文阅读方法",
            "│   ├── projects.md            # 求职项目模板",
            "│   ├── benchmarks.md          # 多模态评测基准",
            "│   ├── data.md                # 数据集来源与准备",
            "│   ├── assets.md              # 参考源码/权重/PDF 状态",
            "│   └── sources.md             # 选题来源与版权说明",
            "└── scripts/",
            "    ├── course_catalog.py      # 课程主清单",
            "    ├── course_catalog_*.py    # 基础、方法、方向课程",
            "    ├── curriculum.py          # 分层、先后顺序和必修/选修",
            "    ├── build_course.py        # 生成课程 README/索引/进度",
            "    ├── asset_catalog.py       # 每课源码/权重映射",
            "    ├── fetch_assets.py        # 克隆源码、下载 PDF 与权重",
            "    ├── check_repo.py          # 校验目录、链接、资源与代码注释",
            "    ├── prepare_datasets.py    # 下载/准备本地小数据",
            "    └── check_gpu.py           # 验证 Blackwell/CUDA",
            "```",
            "",
            "## 相关文档",
            "",
            "- [学习路线与阶段出口](docs/learning-path.md)",
            "- [P0 基础诊断](docs/foundations.md)",
            "- [RTX 5090 本地环境](docs/rtx5090-setup.md)",
            "- [论文阅读方法](docs/paper-reading.md)",
            "- [两个求职项目模板](docs/projects.md)",
            "- [多模态评测基准](docs/benchmarks.md)",
            "- [本地数据集与准备脚本](docs/data.md)",
            "- [参考源码/权重/PDF 状态](docs/assets.md)",
            "- [选题来源与版权说明](docs/sources.md)",
            "",
            "## 维护",
            "",
            "课程列表在 [`scripts/course_catalog.py`](scripts/course_catalog.py) 及 `course_catalog_*.py` 中；分层和顺序在 [`scripts/curriculum.py`](scripts/curriculum.py) 中。改完后运行：",
            "",
            "```bash",
            "python scripts/build_course.py",
            "python scripts/check_repo.py",
            "```",
            "",
            "这会重新生成所有课程 README、课程总览和进度表；不会覆盖 `lecture.md`、`paper/README.md` 等课程源文件。",
            "",
            "## 资源说明",
            "",
            "资料链接均指向原始 arXiv、官方 GitHub、官方文档或公开学习仓库。选题清单参考了 [gelthin 的知乎回答](https://www.zhihu.com/question/647236586/answer/1969190944474628160)，详细说明见 [docs/sources.md](docs/sources.md)。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    slugs = [course["slug"] for course in ORDERED_COURSES]
    if len(set(slugs)) != len(slugs):
        raise ValueError("课程 slug 有重复，请检查 course_catalog*.py")
    if {c["slug"] for c in ORDERED_COURSES} != {c["slug"] for c in COURSES}:
        raise ValueError("curriculum 顺序和 COURSES 不一致")

    COURSE_DIR.mkdir(parents=True, exist_ok=True)
    for index, course in enumerate(ORDERED_COURSES):
        directory = ROOT / course_route(course)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "README.md").write_text(render_course(index, course), encoding="utf-8")

    (COURSE_DIR / "README.md").write_text(render_courses_index(), encoding="utf-8")
    (ROOT / "README.md").write_text(render_root(), encoding="utf-8")
    (ROOT / "PROGRESS.md").write_text(render_progress(), encoding="utf-8")

    print(f"generated {len(ORDERED_COURSES)} courses")
    print(f"root: {ROOT}")


if __name__ == "__main__":
    main()
