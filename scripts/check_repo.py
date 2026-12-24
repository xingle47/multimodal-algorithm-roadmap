r"""Validate the multimodal course repository.

Checks:
- 课程目录与 course_catalog*.py/curriculum.py 完全一致；
- 每门课存在 README、impl、paper、code 等必需文件，且没有 notes.md；
- 本地 Markdown 链接可解析；
- lecture.md 和 paper/README.md 的 LaTeX `$` 定界符配对，paper/README.md 是 7 节详细论文导读；
- 课程 README 已内嵌知识点与原理讲解、原始论文详解；
- impl/core.py 和 impl/run.py 的代码行带有中文行注释；
- 报告论文 PDF、PyTorch 参考代码的本地覆盖情况。

PDF 与权重按设计不进入 Git，因此缺失只报告、不判失败。
Run:
    .venv\Scripts\python.exe scripts/check_repo.py
"""

from __future__ import annotations

import io
import re
import sys
import tokenize
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from curriculum import ORDERED_COURSES, course_route  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COURSES = [ROOT / course_route(course) for course in ORDERED_COURSES]
REQUIRED = [
    "README.md",
    "lecture.md",
    "impl/README.md",
    "impl/core.py",
    "impl/run.py",
    "impl/results.md",
    "code",
    "code/SOURCES.md",
    "paper/README.md",
]
SKIP_PARTS = {
    "code",
    "weights",
    ".venv",
    ".cache",
    ".git",
    ".dsh-diag",
    "node_modules",
    "__pycache__",
}

PAPER_MIN_CJK = 1200
PAPER_SECTIONS = [
    "## 1. 研究背景与问题",
    "## 2. 核心贡献",
    "## 3. 方法与结构",
    "## 4. 数据、训练与实验设置",
    "## 5. 主要结果与证据",
    "## 6. 局限与影响",
    "## 7. 阅读路线与思考题",
]
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def comment_missing_lines(path: Path) -> list[int]:
    text = path.read_text(encoding="utf-8")
    code_lines: set[int] = set()
    comment_lines: set[int] = set()
    prev = None
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            comment_lines.add(tok.start[0])
        elif tok.type in (tokenize.NAME, tokenize.NUMBER, tokenize.OP, tokenize.STRING):
            if tok.type == tokenize.STRING and prev in (
                None,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
            ):
                pass
            else:
                code_lines.add(tok.start[0])
        prev = tok.type
    return sorted(code_lines - comment_lines)


def math_delimiter_errors(text: str) -> list[int]:
    """Return line numbers with unbalanced `$` outside fenced/inline code."""
    bad_lines: list[int] = []
    in_fence = False
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        line = re.sub(r"`[^`]*`", "", line)
        if line.count("$") % 2:
            bad_lines.append(lineno)
    return bad_lines


def has_torch_source(course: Path) -> bool:
    code = course / "code"
    if not code.exists():
        return False
    for path in code.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if re.search(r"(?m)^\s*(?:import\s+torch\b|from\s+torch\b)", text):
            return True
    return False


def link_errors() -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    for md in ROOT.rglob("*.md"):
        if any(part in SKIP_PARTS for part in md.parts):
            continue
        text = md.read_text(encoding="utf-8")
        for _, target in re.findall(r"\[([^\]]*)\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            if not (md.parent / path_part).resolve().exists():
                errors.append((str(md.relative_to(ROOT)), target))
    return errors


def main() -> int:
    errors: list[str] = []
    expected_routes = {course_route(course) for course in ORDERED_COURSES}
    found_routes = {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "courses").glob("*/*/*")
        if p.is_dir()
    }
    missing_dirs = sorted(expected_routes - found_routes)
    extra_dirs = sorted(found_routes - expected_routes)
    if missing_dirs:
        errors.append(f"缺少课程目录：{missing_dirs}")
    if extra_dirs:
        errors.append(f"存在未登记的课程目录：{extra_dirs}")

    missing_pdfs: list[str] = []
    torch_missing: list[str] = []
    code_link_missing: list[str] = []
    math_missing: list[str] = []
    math_unbalanced: list[str] = []
    paper_short: list[str] = []
    paper_sections_missing: list[str] = []
    paper_math_unbalanced: list[str] = []
    paper_title_bad: list[str] = []
    notes_files = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "courses").rglob("notes.md")
    )
    if notes_files:
        errors.append(f"notes.md should be removed: {notes_files}")
    for course in COURSES:
        for rel in REQUIRED:
            if not (course / rel).exists():
                errors.append(f"missing {course.name}/{rel}")
        lecture_path = course / "lecture.md"
        if lecture_path.exists():
            lecture_text = lecture_path.read_text(encoding="utf-8")
            if len(lecture_text.strip()) < 200:
                errors.append(f"{course.name}/lecture.md 内容过短")
            if "$" not in lecture_text:
                math_missing.append(course.name)
            bad_lines = math_delimiter_errors(lecture_text)
            if bad_lines:
                math_unbalanced.append(course.name)
                errors.append(
                    f"{course.name}/lecture.md: unbalanced $ delimiters at lines {bad_lines[:10]}"
                )
        paper_path = course / "paper" / "README.md"
        if paper_path.exists():
            paper_text = paper_path.read_text(encoding="utf-8")
            paper_lines = paper_text.splitlines()
            first_line = paper_lines[0] if paper_lines else ""
            if not first_line.startswith("# ") or "原始论文详解" not in first_line:
                paper_title_bad.append(course.name)
                errors.append(
                    f"{course.name}/paper/README.md 标题应为 `# <课程主题> · 原始论文详解`"
                )
            paper_cjk = len(CJK_RE.findall(paper_text))
            if paper_cjk < PAPER_MIN_CJK:
                paper_short.append(course.name)
                errors.append(
                    f"{course.name}/paper/README.md 中文内容过短（{paper_cjk} < {PAPER_MIN_CJK} 字）"
                )
            missing_sections = [heading for heading in PAPER_SECTIONS if heading not in paper_text]
            if missing_sections:
                paper_sections_missing.append(course.name)
                errors.append(
                    f"{course.name}/paper/README.md missing sections: {missing_sections}"
                )
            bad_paper_lines = math_delimiter_errors(paper_text)
            if bad_paper_lines:
                paper_math_unbalanced.append(course.name)
                errors.append(
                    f"{course.name}/paper/README.md: unbalanced $ delimiters at lines {bad_paper_lines[:10]}"
                )
        if not (course / "paper" / "paper.pdf").exists():
            missing_pdfs.append(course.name)
        if not has_torch_source(course):
            torch_missing.append(course.name)
            errors.append(f"{course.name}: no PyTorch source found under code/")
        readme_path = course / "README.md"
        if readme_path.exists():
            readme_text = readme_path.read_text(encoding="utf-8")
            if "](code)" not in readme_text:
                code_link_missing.append(course.name)
                errors.append(f"{course.name}/README.md missing a local code link")
            if "## 知识点与原理讲解" not in readme_text:
                errors.append(f"{course.name}/README.md missing 知识点与原理讲解 section")
            elif "$" not in readme_text:
                errors.append(
                    f"{course.name}/README.md 未包含 LaTeX 公式，请先运行 scripts/build_course.py"
                )
            if "## 原始论文详解" not in readme_text:
                errors.append(f"{course.name}/README.md missing 原始论文详解 section")
            elif "### 1. 研究背景与问题" not in readme_text:
                errors.append(
                    f"{course.name}/README.md 未内嵌原始论文详解，请先运行 scripts/build_course.py"
                )
            if "notes.md" in readme_text:
                errors.append(f"{course.name}/README.md still references notes.md")

    for course in COURSES:
        for rel in ("impl/core.py", "impl/run.py"):
            file_path = course / rel
            if not file_path.exists():
                continue
            missing = comment_missing_lines(file_path)
            if missing:
                errors.append(
                    f"{course.name}/{rel}: {len(missing)} code lines lack line comments: {missing[:10]}"
                )

    broken_links = link_errors()
    for source, target in broken_links:
        errors.append(f"broken local link in {source}: {target}")

    print(f"courses checked: {len(COURSES)}")
    print(
        f"lectures with LaTeX math: {len(COURSES) - len(math_missing)}/{len(COURSES)}; "
        f"missing: {math_missing}; unbalanced: {math_unbalanced}"
    )
    print(f"pdfs present: {len(COURSES) - len(missing_pdfs)}/{len(COURSES)}; missing: {missing_pdfs}")
    print(f"notes.md present: {len(notes_files)}")
    bad_paper = (
        set(paper_short)
        | set(paper_sections_missing)
        | set(paper_math_unbalanced)
        | set(paper_title_bad)
    )
    print(
        f"paper details: {len(COURSES) - len(bad_paper)}/{len(COURSES)} OK; "
        f"short: {paper_short}; missing sections: {paper_sections_missing}; "
        f"bad title: {paper_title_bad}; math unbalanced: {paper_math_unbalanced}"
    )
    if math_missing:
        errors.append(f"lecture.md without LaTeX math ($...$): {math_missing}")
    print(
        f"courses with PyTorch reference code: {len(COURSES) - len(torch_missing)}/{len(COURSES)}; "
        f"missing: {torch_missing}"
    )
    print(f"course READMEs without code link: {code_link_missing}")
    print(f"broken local links: {len(broken_links)}")
    if errors:
        print(f"FAILED: {len(errors)} issues")
        for err in errors[:60]:
            print(" -", err)
        return 1
    print("OK: required files, links, paper details, math, line comments and PyTorch reference-code coverage all pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
