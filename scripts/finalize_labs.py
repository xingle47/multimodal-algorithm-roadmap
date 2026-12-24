"""Finalize new course labs: README, offline reference code, sources, run results.

Usage:
    .venv\\Scripts\\python scripts\\finalize_labs.py
    .venv\\Scripts\\python scripts\\finalize_labs.py --only p0-diagnostic --no-run
    .venv\\Scripts\\python scripts\\finalize_labs.py --run

Each newly added course has a ``code`` field in course_catalog*.py.
For every such course this script:
- writes impl/README.md if missing (and --force-readme is given);
- copies impl/core.py into code/reference.py with an offline note;
- creates code/SOURCES.md from asset_catalog;
- executes impl/run.py and stores the real stdout/stderr in impl/results.md;
- writes docs/lab-run-report.md.

It never changes the 41 original courses.
"""

from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from course_catalog import COURSES  # noqa: E402
from curriculum import course_code, course_rel, course_route, prerequisites_text, tier_of  # noqa: E402
import fetch_assets  # noqa: E402

NEW_COURSES = [course for course in COURSES if course.get("code")]


def course_root(slug: str) -> Path:
    return ROOT / course_route(slug)


def symbols_from_core(core_path: Path) -> list[tuple[str, str]]:
    if not core_path.exists():
        return []
    try:
        tree = ast.parse(core_path.read_text(encoding="utf-8"))
    except SyntaxError:
        return []
    symbols: list[tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("_"):
                continue
            doc = (ast.get_docstring(node) or "").strip().splitlines()
            symbols.append((node.name, doc[0] if doc else ""))
    return symbols


def write_impl_readme(course: dict, force: bool = False) -> None:
    slug = course["slug"]
    impl = course_root(slug) / "impl"
    target = impl / "README.md"
    if target.exists() and not force:
        return
    impl.mkdir(parents=True, exist_ok=True)
    symbols = symbols_from_core(impl / "core.py")
    lines: list[str] = [
        f"# {course['topic']} · 机制实验",
        "",
        "> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。",
        f"> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)",
        "",
        f"- 课程代码：`{course_code(course)}`",
        f"- 阶段/性质：{course['stage']} / {tier_of(course)}",
        f"- 先修：{prerequisites_text(course)}",
        f"- 主论文：**{course['title']}**（{course['year']}）",
        "",
        "## 1. 一句话目标",
        "",
        course["why"],
        "",
        "## 2. 这节的机制实验做什么",
        "",
        course["practice"],
        "",
        "## 3. 数据流与代码入口",
        "",
        "- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。",
        "- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。",
        "- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。",
        "",
    ]
    if symbols:
        lines += ["## 4. 核心符号（自动从 core.py 提取）", ""]
        for name, doc in symbols:
            lines.append(f"- `{name}`：{doc or '见代码中的行注释'}")
        lines.append("")
    else:
        lines += ["## 4. 核心符号", "", "- `core.py` 尚未提供；请查看本页末尾的运行状态。", ""]
    lines += [
        "## 5. 实验设置与结果",
        "",
        "见 [results.md](results.md)。运行命令：",
        "",
        "```bash",
        f".venv\\Scripts\\python.exe courses\\{course_rel(slug).replace('/', chr(92))}\\impl\\run.py",
        "```",
        "",
        "## 6. 与原论文/完整实现的差异（必须诚实）",
        "",
        "- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。",
        "- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。",
        "- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。",
        "",
        "## 7. 自测问题",
        "",
    ]
    for number, question in enumerate(course["questions"], start=1):
        lines.append(f"{number}. {question}")
    lines += [
        "",
        "## 8. 实验记录",
        "",
        "- 环境 / seed / 参数量：",
        "- 关键形状和公式：",
        "- 至少一个失败样例：",
        "- 若把本实验迁移到真实模型，最先要改什么？",
        "",
    ]
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"[readme] {slug}")


def write_reference(slug: str) -> None:
    core = course_root(slug) / "impl" / "core.py"
    code_dir = course_root(slug) / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    if not core.exists():
        return
    header = [
        "# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。",
        "# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。",
        "",
    ]
    (code_dir / "reference.py").write_text(
        "\n".join(header) + core.read_text(encoding="utf-8"), encoding="utf-8"
    )


def write_sources(slug: str) -> None:
    code_dir = course_root(slug) / "code"
    code_dir.mkdir(parents=True, exist_ok=True)
    fetch_assets.write_code_sources(slug)


def run_lab(course: dict, timeout: int) -> tuple[str, str, float]:
    slug = course["slug"]
    run_path = course_root(slug) / "impl" / "run.py"
    results_path = course_root(slug) / "impl" / "results.md"
    if not run_path.exists():
        message = "run.py 尚未提供。"
        results_path.write_text(
            f"# {course['topic']} · 运行结果\n\n- 命令：`courses/{course_rel(slug)}/impl/run.py`\n- 状态：**未运行**（run.py 缺失）\n\n"
            "补上 `impl/run.py` 后重新运行 `scripts/finalize_labs.py`。\n",
            encoding="utf-8",
        )
        return "未运行", message, 0.0
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    start = time.perf_counter()
    try:
        completed = subprocess.run(
            [sys.executable, str(run_path)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        elapsed = time.perf_counter() - start
        stdout = completed.stdout.strip()
        stderr = completed.stderr.strip()
        status = "通过" if completed.returncode == 0 else f"失败（退出码 {completed.returncode}）"
        output = stdout or "(无 stdout)"
        if stderr:
            output += "\n\n[stderr]\n" + stderr
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - start
        status = f"超时（>{timeout}s）"
        output = "训练超时；请缩小模型、步数或数据规模。"
    results_path.write_text(
        "\n".join(
            [
                f"# {course['topic']} · 机制实验结果",
                "",
                f"- 命令：`.venv\\Scripts\\python.exe courses\\{course_rel(slug).replace('/', chr(92))}\\impl\\run.py`",
                f"- 状态：**{status}**",
                f"- 实际墙钟时间：{elapsed:.2f}s",
                "- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。",
                "",
                "## 实际输出",
                "",
                "```text",
                output,
                "```",
                "",
                "## 怎么读这些数字",
                "",
                "- 这些数字用于检查机制是否正确、对照方向是否符合预期。",
                "- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"[run] {slug}: {status} ({elapsed:.1f}s)")
    return status, output, elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="comma-separated new course slugs")
    parser.add_argument("--no-run", action="store_true")
    parser.add_argument("--force-readme", action="store_true")
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()

    selected = [item.strip() for item in args.only.split(",") if item.strip()]
    known = {course["slug"] for course in NEW_COURSES}
    unknown = sorted(set(selected) - known)
    if unknown:
        raise SystemExit(f"unknown new-course slug(s): {unknown}")
    courses = [c for c in NEW_COURSES if not selected or c["slug"] in set(selected)]

    statuses: dict[str, str] = {}
    messages: dict[str, str] = {}
    timings: dict[str, float] = {}
    for course in courses:
        slug = course["slug"]
        write_impl_readme(course, force=args.force_readme)
        write_reference(slug)
        write_sources(slug)
        if not args.no_run:
            status, message, elapsed = run_lab(course, timeout=args.timeout)
            statuses[slug] = status
            messages[slug] = message
            timings[slug] = elapsed

    if statuses:
        report = [
            "# 新课程机制实验运行报告",
            "",
            "由 `scripts/finalize_labs.py` 生成。失败项先看对应 `impl/results.md` 的 stderr。",
            "",
            "| 课程 | 状态 | 耗时(s) |",
            "|---|---|---:|",
        ]
        for course in courses:
            slug = course["slug"]
            report.append(
                f"| [`{slug}`](../{course_route(slug)}/README.md) | {statuses.get(slug, '未运行')} | {timings.get(slug, 0.0):.2f} |"
            )
        report += [
            "",
            "未运行/失败的课程：",
            "",
        ]
        failed = [c["slug"] for c in courses if not statuses.get(c["slug"], "").startswith("通过")]
        report += [f"- `{slug}`" for slug in failed] or ["- 无"]
        report.append("")
        (ROOT / "docs" / "lab-run-report.md").write_text("\n".join(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
