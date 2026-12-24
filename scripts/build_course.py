"""根据课程元数据生成课程 README、索引和进度表。

用法：
    python scripts/build_course.py

生成内容：
- 每门课 README.md；
- 仅新建缺失的 notes.md，不覆盖已有个人笔记；
- courses/README.md、根 README.md、PROGRESS.md。

分层、必修/选修、阶段描述由 scripts/curriculum.py 决定。
"""

from __future__ import annotations

from pathlib import Path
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
    elective_courses,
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


def render_course(index: int, course: dict) -> str:
    slug = course["slug"]
    title = course["title"]
    arxiv = course["arxiv"]
    stage = stage_of(course)
    tier = tier_of(course)
    prev_course = ORDERED_COURSES[index - 1] if index > 0 else None
    next_course = ORDERED_COURSES[index + 1] if index + 1 < len(ORDERED_COURSES) else None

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
        ("impl/README.md", "原理与数据流（先读）"),
        ("impl/diagnostic.py", "基础诊断脚本（先跑）"),
        ("impl/core.py", "PyTorch 机制实现（逐行注释）"),
        ("impl/run.py", "可复跑机制实验"),
        ("impl/results.md", "机制实验运行结果"),
        ("code", "本地参考代码"),
        ("code/SOURCES.md", "参考代码来源与许可"),
        ("paper/README.md", "论文原文与阅读提示"),
    ):
        if (COURSE_DIR / slug / relative).exists():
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
        "能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结",
        "完成本课机制实现或诊断，留下可复跑的命令、测试或日志",
        "完成机制实验，至少做一个消融/对照，并保存一个失败样例",
        "做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐",
        "在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点",
    ]
    for item in criteria:
        lines.append(f"- [ ] {item}")
    lines.append("")
    lines.append("## 导航")
    lines.append("")
    nav: list[str] = ["[返回课程总览](../README.md)", "[学习进度](../../PROGRESS.md)", "[本课笔记](notes.md)"]
    if prev_course:
        nav.append(f"[← 上一站：{prev_course['topic']}](../{prev_course['slug']}/README.md)")
    if next_course:
        nav.append(f"[下一站：{next_course['topic']} →](../{next_course['slug']}/README.md)")
    lines.append(" · ".join(nav))
    lines.append("")
    return "\n".join(lines)


def render_notes(course: dict) -> str:
    return "\n".join(
        [
            f"# {course['topic']} 学习笔记",
            "",
            f"> 课程：`{course_code(course)}`｜论文：**{course['title']}**",
            "",
            "## 1. 一句话总结",
            "",
            "",
            "## 2. 问题、动机与贡献",
            "",
            "",
            "## 3. 架构/方法",
            "",
            "",
            "## 4. 数据、训练目标与实验",
            "",
            "",
            "## 5. 我自己的实验记录",
            "",
            "- 环境：",
            "- 命令：",
            "- 指标：",
            "- 失败样例：",
            "- 显存 / 延迟：",
            "",
            "## 6. 消融/对照",
            "",
            "",
            "## 7. 可迁移到我的项目吗",
            "",
            "",
            "## 8. 仍未解决的问题",
            "",
            "",
        ]
    )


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
        "1. **先诊断**：先完成 `P0.1`。诊断通过就直接进入 `L`；不通过先补最短路径，不要开始背模型名。",
        "2. **再走主线**：`L → M1 → M2 → M3`。主线按阶段顺序执行，每门课先做机制实验，再做真实任务。",
        "3. **最后选方向**：`G/A/V/R/E/T` 是选修方向。完成主线后，先选 1-2 个方向；不要同时开始全部方向。",
        "4. **案例库按需读**：`C` 中的模型家族不是必修清单，也没有进度要求。面试前按目标岗位挑 2-3 篇精读。",
        "5. **评测基准默认不单独建课**：MMMU、MathVista、HallusionBench、MMBench、POPE 的统一入口仍见 [`docs/benchmarks.md`](../docs/benchmarks.md)，实验部分归入 MM4。",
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
        for course in courses:
            code = course_code(course)
            lines.append(
                f"- [`{code} · {course['topic']}`]({course['slug']}/README.md) — {course['title']}"
            )
        lines.append("")
    lines.append("## 必做与选修")
    lines.append("")
    lines.append(f"- 必修主线：{counts['required']} 门（P0 / L / M1 / M2 / M3）")
    lines.append(f"- 方向选修：{counts['elective']} 门（G 生成、A 音频、V 视频、R 检索与文档、E 3D/具身/Agent、T 推理）")
    lines.append(f"- 案例库：{counts['case']} 门（C，按需阅读）")
    lines.append("")
    lines.append("返回 [根目录 README](../README.md) · 查看 [学习进度](../PROGRESS.md)。")
    lines.append("")
    return "\n".join(lines)


def render_progress_table(courses: list[dict]) -> list[str]:
    lines = [
        "| 课程 | 论文 | 机制实现 | 真实实验 | 消融/失败分析 | 笔记 |",
        "|---|---|---|---|---|---|",
    ]
    for course in courses:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"[{course_code(course)} · {course['topic']}](courses/{course['slug']}/README.md)",
                    "[ ]",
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
        "- **论文**：能回答本课 README 的问题，并写出 5 句总结。",
        "- **机制实现**：跑通本课 `impl` 或诊断，且能解释关键张量和公式。",
        "- **真实实验**：完成 `real_practice` 中的数据/模型/评测闭环，留下命令、日志和指标。",
        "- **消融/失败分析**：至少改变一个变量做对照，保存一个失败样例。",
        "- **笔记**：链接到 `notes.md` 或一个外部报告。",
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
        lines.append(f"- [{course_code(course)} · {course['topic']}](courses/{course['slug']}/README.md) — {course['title']}")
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
        "- **必修**是 `P0.1 → L → M1 → M2 → M3`；不要跳级刷模型版本。",
        "- **选修**是 `G/A/V/R/E/T`；完成主线后先选 1-2 个方向，不要一次铺开所有模态。",
        "- **案例库**是模型家族与扩展论文，按需阅读，不进入进度，不要求逐篇精读。",
        "- 第一阶段先做 [P0.1 基础诊断](courses/p0-diagnostic/README.md)；没有通过诊断就先补基础，不必急着读论文。",
        "",
        "## 快速开始",
        "",
        "1. 按 [RTX 5090 本地环境](docs/rtx5090-setup.md) 配置 WSL2 / PyTorch / 推理环境。",
        "2. 跑 `python scripts/prepare_datasets.py`，准备 Tiny Shakespeare、CIFAR-10 子集等本地小数据。",
        "3. 打开 [课程总览](courses/README.md) 和 [学习路线](docs/learning-path.md)，按阶段前进。",
        "4. 每门课先读 `impl/README.md`，跑 `impl/run.py`（或 P0 的 `impl/diagnostic.py`），再读论文和官方参考代码。",
        "5. 每门课必须完成 `real_practice` 中的真实任务或在自己的项目里做等价实验，然后把证据写进 `notes.md` 和 [学习进度](PROGRESS.md)。",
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
            "1. **P0**：`P0.1` 基础诊断。数学、PyTorch、attention、优化和评测，不会的按 README 补；全过则跳过。",
            "2. **L**：`01` Transformer → LLM 组件（tokenizer / RMSNorm / SwiGLU / 解码）→ 位置编码 → 优化器与训练工程 → 推理效率。",
            "3. **M1**：ViT → 视觉自监督 → CLIP → SigLIP → 多模态融合 → BLIP / BLIP-2 → Flamingo。",
            "4. **M2**：LLaVA → LLaVA-1.5 → 设计空间（Prismatic / What matters）→ LLaVA-OneVision。",
            "5. **M3**：多模态数据 → 评测 → 对齐（DPO / RLHF / GRPO）。",
            "",
            "主线的出口不是“读完”，而是至少完成两个可展示的实验：一个 CLIP/SigLIP 或融合机制的对照实验，一个 3B-7B VLM 的数据/微调/评测闭环。",
            "",
            "## 选修方向",
            "",
            "- **G 生成模型**：DDPM/DDIM → VQ-VAE/离散 token → Flow Matching/DiT → Show-o/Janus 等统一模型。",
            "- **A 音频与语音**：Mel/STFT → Whisper 与 wav2vec → CLAP/Audio LMs → Qwen2.5-Omni 的流式语音。",
            "- **V 视频**：tubelet 与时空 attention → 长视频 token 压缩 → Video-LLaVA。",
            "- **R 检索与文档**：DPR/ColBERT → ColPali → OCR-free 文档理解。",
            "- **E 3D、具身与 Agent**：NeRF/3DGS → OpenVLA/RT-2 → GUI grounding 与 OSWorld。",
            "- **T 推理**：V*、视觉搜索、CoT、自洽投票和测试时扩展。",
            "",
            "## 每门课的固定流程",
            "",
            "1. 看本课 `impl/README.md`，先把数据和张量流画出来。",
            "2. 跑 `impl/run.py` 或 `impl/diagnostic.py`，对照 `impl/results.md` 复现一次。",
            "3. 读论文和扩展论文，把公式、实现、实验三者对齐。",
            "4. 读 `code/` 的本地参考实现，写清它和论文/实现的差异。",
            "5. 做 `real_practice`：真实数据、基线、指标、显存/延迟、失败样例，一个都不能少。",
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
            "│   ├── p0-diagnostic/         # P0 基础诊断",
            "│   ├── llm-*/                 # LLM 基础",
            "│   ├── 01-41-*/               # 原有论文与模型案例",
            "│   └── <new-topic>/           # 多模态方法、方向选修",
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
            "这会重新生成所有课程 README、课程总览和进度表；不会覆盖已有的 `notes.md` 个人笔记。",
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
        directory = COURSE_DIR / course["slug"]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "README.md").write_text(render_course(index, course), encoding="utf-8")
        notes = directory / "notes.md"
        if not notes.exists():
            notes.write_text(render_notes(course), encoding="utf-8")

    (COURSE_DIR / "README.md").write_text(render_courses_index(), encoding="utf-8")
    (ROOT / "README.md").write_text(render_root(), encoding="utf-8")
    (ROOT / "PROGRESS.md").write_text(render_progress(), encoding="utf-8")

    print(f"generated {len(ORDERED_COURSES)} courses")
    print(f"root: {ROOT}")


if __name__ == "__main__":
    main()
