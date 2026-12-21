r"""Validate the multimodal course repository.

Checks:
- 41 numbered course directories exist and contain required docs/code.
- Every course has a vendored PyTorch reference source under code/.
- Every local Markdown link in the repository resolves.
- Every line of `impl/core.py` and `impl/run.py` has a Chinese-style line comment.
- Every course has a generated bilingual reading file with the expected sections.
- Reports local PDF availability (PDFs are deliberately gitignored).

Run:
    .venv\Scripts\python.exe scripts\check_repo.py
"""

from __future__ import annotations

import io
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COURSES = sorted(
    p for p in (ROOT / "courses").iterdir() if p.is_dir() and re.match(r"^\d{2}-", p.name)
)
REQUIRED = [
    "README.md",
    "notes.md",
    "impl/README.md",
    "impl/core.py",
    "impl/run.py",
    "impl/results.md",
    "code",
    "code/SOURCES.md",
    "paper/README.md",
    "paper/bilingual.md",
]
SKIP_PARTS = {"code", "weights", ".venv", ".cache", ".git", "node_modules", "__pycache__"}
BILINGUAL_MARKERS = [
    "## 2. Abstract / 摘要",
    "### English Abstract",
    "### 中文摘要",
    "## 3. Section Guide / 逐节导读",
    "## 4. Key Terms / 关键术语",
    "## 5. Method Data Flow / 方法数据流",
    "## 6. Results & Limitations / 结果与局限",
    "## 7. Reading Questions / 读后问题",
]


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
    if len(COURSES) != 41:
        errors.append(f"expected 41 course directories, found {len(COURSES)}")

    bilingual_missing_mt: list[str] = []
    missing_pdfs: list[str] = []
    torch_missing: list[str] = []
    code_link_missing: list[str] = []
    for course in COURSES:
        for rel in REQUIRED:
            if not (course / rel).exists():
                errors.append(f"missing {course.name}/{rel}")
        bilingual = course / "paper" / "bilingual.md"
        if bilingual.exists():
            text = bilingual.read_text(encoding="utf-8")
            for marker in BILINGUAL_MARKERS:
                if marker not in text:
                    errors.append(f"missing marker in {course.name}/paper/bilingual.md: {marker}")
            if "本地 MarianMT" not in text:
                bilingual_missing_mt.append(course.name)
        if not (course / "paper" / "paper.pdf").exists():
            missing_pdfs.append(course.name)
        if not has_torch_source(course):
            torch_missing.append(course.name)
            errors.append(f"{course.name}: no PyTorch source found under code/")
        readme_path = course / "README.md"
        if readme_path.exists() and "](code)" not in readme_path.read_text(encoding="utf-8"):
            code_link_missing.append(course.name)
            errors.append(f"{course.name}/README.md missing a local code link")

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
    print(f"bilingual files: {len(list((ROOT / 'courses').glob('*/paper/bilingual.md')))}")
    print(f"pdfs present: {41 - len(missing_pdfs)}/41; missing: {missing_pdfs}")
    print(
        f"courses with PyTorch reference code: {len(COURSES) - len(torch_missing)}/{len(COURSES)}; "
        f"missing: {torch_missing}"
    )
    print(f"course READMEs without code link: {code_link_missing}")
    print(f"bilingual files without NMT marker: {bilingual_missing_mt}")
    print(f"broken local links: {len(broken_links)}")
    if errors:
        print(f"FAILED: {len(errors)} issues")
        for err in errors[:40]:
            print(" -", err)
        return 1
    print(
        "OK: required files, links, line comments, bilingual structure "
        "and PyTorch reference-code coverage all pass"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
