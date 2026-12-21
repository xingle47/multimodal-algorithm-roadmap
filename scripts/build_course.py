"""根据 course_catalog.py 生成课程 README、索引和进度表。

用法：
    python scripts/build_course.py

说明：
- 会覆盖每个课程目录下的 README.md、courses/README.md、PROGRESS.md。
- 不会覆盖已经存在的 notes.md，个人笔记可以安全地写在里面。
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from course_catalog import COURSES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COURSE_DIR = ROOT / "courses"


def link_text(label: str, url: str) -> str:
    return f"[{label}]({url})"


def render_course(index: int, course: dict) -> str:
    slug = course["slug"]
    title = course["title"]
    arxiv = course["arxiv"]
    prev_course = COURSES[index - 1] if index > 0 else None
    next_course = COURSES[index + 1] if index + 1 < len(COURSES) else None

    lines: list[str] = []
    lines.append(f"# {index + 1:02d} · {course['topic']}")
    lines.append("")
    lines.append(f"> {course['stage']}　｜　原始论文：**{title}**")
    lines.append("")
    if course.get("note"):
        lines.append(f"> **提示**：{course['note']}")
        lines.append("")

    materials: list[tuple[str, str]] = []
    for relative, label in (
        ("impl/README.md", "原理与数据流（先读）"),
        ("impl/core.py", "最小 PyTorch 核心实现（逐行注释）"),
        ("impl/run.py", "可复跑实验"),
        ("impl/results.md", "真实运行结果"),
        ("code", "本地官方/参考 PyTorch 源码"),
        ("code/SOURCES.md", "源码来源、commit 与许可"),
        ("paper/bilingual.md", "论文中英双语精读"),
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
    lines.append("## 官方资源")
    lines.append("")
    if course["official"]:
        for label, url in course["official"]:
            lines.append(f"- {link_text(label, url)}")
    else:
        lines.append("- 这个主题没有独立的官方代码仓库；以原始论文、官方模型仓库和下面的课程资料为主。")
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
    lines.append("## RTX 5090 实践任务")
    lines.append("")
    lines.append(course["practice"])
    lines.append("")
    lines.append("## 完成标准")
    lines.append("")
    lines.append("- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性")
    lines.append("- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志")
    lines.append("- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）")
    lines.append("- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题")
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
            f"> 课程：`{course['slug']}`｜论文：**{course['title']}**",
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
            "## 5. 5090 实践记录",
            "",
            "- 环境：",
            "- 命令：",
            "- 指标：",
            "- 显存 / 延迟：",
            "",
            "## 6. 失败案例与疑问",
            "",
            "",
            "## 7. 能迁移到我的项目吗",
            "",
            "",
        ]
    )


def render_courses_index() -> str:
    lines: list[str] = [
        "# 课程总览",
        "",
        f"共 {len(COURSES)} 个主题。P0 已跳过，从 P1 开始。",
        "",
        "## 怎么读",
        "",
        "1. **主线**：`01 Transformer → 02 ResNet → 03 ViT → 05 CLIP → 08 LLaVA → 09 LLaVA-1.5 → 10 VLM 综述`。",
        "2. **交叉补充**：`04 Swin`、`06 BLIP`、`07 BLIP-2`，按需要插在主线的相应位置。",
        "3. **模型家族**：`11-26` 是扩展阅读。每个家族先读 2-3 篇，其余泛读摘要、架构图和实验表，不要线性逐篇精读。",
        "4. **P2 进阶**：`27-41` 是顶会/预印本进阶论文。先读设计空间与训练配方（Prismatic、What matters、Cambrian-1），再读统一/全模态（Show-o、Janus、Qwen2.5-Omni）、检索（ColPali）和视频（Video-LLaVA）。",
        "5. **评测基准**：MMMU、MathVista、HallusionBench、MMBench、POPE 不单独建模型目录，统一见 `docs/benchmarks.md`。",
        "",
        "每篇读完都要回答 README 里的问题，并完成 5090 任务。不要只做“读过”的标记。",
        "",
        "## 全部课程",
        "",
        "| # | 主题 | 原始论文 | 阶段 | 课程 |",
        "|---:|---|---|---|---|",
    ]
    for index, course in enumerate(COURSES, start=1):
        arxiv = course["arxiv"]
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    course["topic"],
                    f"[{course['title']}](https://arxiv.org/abs/{arxiv})",
                    course["stage"],
                    f"[README]({course['slug']}/README.md)",
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("## 学习阶段")
    lines.append("")
    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for course in COURSES:
        groups.setdefault(course["stage"], []).append(course)
    for stage, items in groups.items():
        lines.append(f"### {stage}")
        lines.append("")
        lines.append("、".join(f"[{item['topic']}]({item['slug']}/README.md)" for item in items))
        lines.append("")
    lines.append("返回 [根目录 README](../README.md) · 查看 [学习进度](../PROGRESS.md)。")
    lines.append("")
    return "\n".join(lines)


def render_progress() -> str:
    lines: list[str] = [
        "# 学习进度",
        "",
        "把 `[ ]` 改成 `[x]`。每周更新一次即可；不要为了勾满而跳过实践。",
        "",
        "| # | 主题 | 读论文 | 跑通代码 | 5090 任务 | 笔记 |",
        "|---:|---|---|---|---|---|",
    ]
    for index, course in enumerate(COURSES, start=1):
        lines.append(
            f"| {index} | [{course['topic']}](courses/{course['slug']}/README.md) | [ ] | [ ] | [ ] | [ ] |"
        )
    lines.append("")
    return "\n".join(lines)


def render_root() -> str:
    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for course in COURSES:
        groups.setdefault(course["stage"], []).append(course)

    lines: list[str] = [
        "# 多模态算法学习路线（VLM）",
        "",
        "面向多模态 / 视觉语言算法岗的学习仓库。前置 P0 已跳过，直接从 P1 开始。",
        "",
        "> 适合有后端工程经验、数学和机器学习基础需要边做边补的人。目标不是“看完所有论文”，而是能读论文、跑模型、做评测、做微调，并把它部署成能讲清楚的项目。",
        "",
        "本机硬件：**RTX 5090 32GB**。所有实践任务按单卡显存设计。",
        "",
        "## 快速开始",
        "",
        "1. 按 [RTX 5090 本地环境](docs/rtx5090-setup.md) 配好 WSL2 / PyTorch / 推理环境；本仓库的 `.venv` 已建立，创建方式见文档。",
        "2. 运行 `.venv\\Scripts\\python scripts\\prepare_datasets.py` 准备 Tiny Shakespeare 和 CIFAR-10 子集。",
        "3. 打开 [课程总览](courses/README.md)，先走主线；每课的简易实现从 `impl/README.md` 开始。",
        "4. 每课按 README 的“读完要能回答”和“RTX 5090 实践任务”执行，笔记写进该课的 `notes.md`。",
        "5. 在 [学习进度](PROGRESS.md) 记录完成情况。",
        "",
        "## 参考源码、权重与论文",
        "",
        "- 每课 `code/` 已纳入 Git，包含官方或高星 PyTorch 参考源码；来源、commit 与许可同时见各课 `code/SOURCES.md`。",
        "- 为控制仓库体积，源码快照裁剪了图片、视频、PDF、权重和大体积数据文件；第10课为综述，使用 CLIP 作为代表性高星参考实现。",
        "- `weights/` 和 `paper/*.pdf` 仍只保存在本地，不进入 Git。官方无 PyTorch 仓库时，清单会标注原因并改用高 star 的 PyTorch 复刻。",
        "- 本地状态和上游链接：[docs/assets.md](docs/assets.md)。",
        "",
        "## 课程地图",
        "",
    ]
    for stage, items in groups.items():
        lines.append(f"### {stage}")
        lines.append("")
        lines.append(" · ".join(f"[{item['topic']}](courses/{item['slug']}/README.md)" for item in items))
        lines.append("")

    lines.extend(
        [
            "## 推荐阅读顺序",
            "",
            "**主线**：Transformer → ResNet → ViT → CLIP → LLaVA → LLaVA-1.5 → VLM 综述。",
            "",
            "**穿插**：Swin、BLIP、BLIP-2。Swin 放在 ViT 后；BLIP 系列放在 CLIP 后、LLaVA 前。",
            "",
            "**扩展**：Qwen、InternVL、GLM、MiniCPM、DeepSeek、PaliGemma、Seed、Kimi。先挑 2-3 个家族精读，其他泛读。",
            "",
            "**进阶**：P2 的 15 篇按“设计空间 → 架构 → 统一/全模态 → 检索/视频”阅读。建议先读 Prismatic、What matters、Cambrian-1 建立设计判断，再读 Flamingo、Show-o、Janus、ColPali。",
            "",
            "**评测基准**：MMMU、MathVista、HallusionBench、MMBench、POPE 的用途和官方仓库见 [`docs/benchmarks.md`](docs/benchmarks.md)。",
            "",
            "## 每课的固定流程",
            "",
            "1. 先看本课 `impl/README.md` 和 `impl/core.py`：理解最小 PyTorch 核心模块、张量形状和数据流。",
            "2. 运行 `impl/run.py`，对照 `impl/results.md` 看实际输出、loss/指标和可复现命令。",
            "3. 看 `paper/bilingual.md` 和论文 PDF：把实现映射回论文方法、实验和局限。",
            "4. 再读 `code/` 里的官方/参考 PyTorch 源码，在 `notes.md` 写下实现差异和可迁移点。",
            "",
            "## 目录结构",
            "",
            "```text",
            ".",
            "├── README.md                  # 总览",
            "├── PROGRESS.md                # 学习进度",
            "├── requirements.txt           # 实验依赖清单（venv 复用系统 CUDA PyTorch）",
            "├── data/                      # 本地开源数据集与缓存（gitignore）",
            "├── courses/",
            "│   └── <topic>/",
            "│       ├── README.md",
            "│       ├── notes.md",
            "│       ├── impl/              # 手写简易 PyTorch 实现、原理、实验与结果",
            "│       ├── paper/             # 论文 PDF（本地）与中英双语精读",
            "│       ├── code/              # 官方/参考 PyTorch 源码（已纳入 Git；大资产裁剪）",
            "│       └── weights/           # 可用权重（本地，gitignore）",
            "├── docs/",
            "│   ├── rtx5090-setup.md       # 本地环境与显存规划",
            "│   ├── paper-reading.md       # 论文阅读方法",
            "│   ├── projects.md            # 用于求职的两个项目模板",
            "│   ├── github-setup.md        # 本地仓库推送到 GitHub",
            "│   ├── benchmarks.md          # MMMU/MathVista/HallusionBench 等评测基准",
            "│   ├── paper-bilingual-policy.md # 论文原文与中英对照策略",
            "│   ├── data.md                # 本地数据集来源与准备脚本",
            "│   ├── assets.md              # 参考源码/权重/PDF 状态",
            "│   └── sources.md             # 选题来源与版权说明",
            "└── scripts/",
            "    ├── course_catalog.py      # 课程元数据（改这里）",
            "    ├── build_course.py        # 生成 README/索引/进度表",
            "    ├── asset_catalog.py       # 每课源码/权重映射",
            "    ├── fetch_assets.py        # 克隆源码、下载 PDF 与权重",
            "    ├── generate_bilingual.py  # 生成 paper/bilingual.md（中英对照）",
            "    ├── check_repo.py          # 验证课程文件、链接、注释和双语材料",
            "    ├── prepare_datasets.py   # 下载/准备本地小数据集",
            "    └── check_gpu.py           # 验证 Blackwell/CUDA",
            "```",
            "",
            "## 相关文档",
            "",
            "- [RTX 5090 本地环境](docs/rtx5090-setup.md)",
            "- [论文阅读方法](docs/paper-reading.md)",
            "- [两个求职项目模板](docs/projects.md)",
            "- [GitHub 建库与推送](docs/github-setup.md)",
            "- [多模态评测基准](docs/benchmarks.md)",
            "- [论文原文与中英对照策略](docs/paper-bilingual-policy.md)",
            "- [本地数据集与准备脚本](docs/data.md)",
            "- [参考源码/权重/PDF 状态](docs/assets.md)",
            "- [选题来源与版权说明](docs/sources.md)",
            "",
            "## 维护",
            "",
            "课程列表在 [`scripts/course_catalog.py`](scripts/course_catalog.py) 中。改完后运行：",
            "",
            "```bash",
            "python scripts/build_course.py",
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
    COURSE_DIR.mkdir(parents=True, exist_ok=True)
    for index, course in enumerate(COURSES):
        directory = COURSE_DIR / course["slug"]
        directory.mkdir(parents=True, exist_ok=True)

        (directory / "README.md").write_text(render_course(index, course), encoding="utf-8")

        notes = directory / "notes.md"
        if not notes.exists():
            notes.write_text(render_notes(course), encoding="utf-8")

    (COURSE_DIR / "README.md").write_text(render_courses_index(), encoding="utf-8")
    (ROOT / "README.md").write_text(render_root(), encoding="utf-8")
    (ROOT / "PROGRESS.md").write_text(render_progress(), encoding="utf-8")

    duplicates = {course["slug"] for course in COURSES}
    if len(duplicates) != len(COURSES):
        raise ValueError("课程 slug 有重复，请检查 course_catalog.py")

    print(f"generated {len(COURSES)} courses")
    print(f"root: {ROOT}")


if __name__ == "__main__":
    main()
