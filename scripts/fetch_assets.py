"""Fetch local course assets: PyTorch code, arXiv PDFs and optional weights.

Examples:
    python scripts/fetch_assets.py --code --papers --docs-only
    python scripts/fetch_assets.py --only vit,swin-transformer --code
    python scripts/fetch_assets.py --weights
    python scripts/fetch_assets.py --weights --all-weights --only vit

By default (no mode flags) it clones PyTorch code, downloads paper PDFs and
regenerates docs/assets.md. It does NOT download the selected model weights
unless --weights is explicitly passed, because some checkpoints are large.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
COURSES_DIR = ROOT / "courses"

# Set mirror/cache before importing huggingface_hub so it uses the same
# endpoint/cache as scripts/prepare_datasets.py.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from course_catalog import COURSES  # noqa: E402
from asset_catalog import ASSETS  # noqa: E402
from curriculum import ORDERED_COURSES, course_code, course_rel, course_route  # noqa: E402


def course_dir(slug: str) -> Path:
    return ROOT / course_route(slug)

try:
    from huggingface_hub import HfApi, snapshot_download  # noqa: E402
except Exception:  # pragma: no cover - import environment dependent
    HfApi = None
    snapshot_download = None


def run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 1200) -> subprocess.CompletedProcess:
    """Run a command with git prompts and Git LFS smudge disabled."""
    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    env.setdefault("GIT_LFS_SKIP_SMUDGE", "1")
    print("$", subprocess.list2cmdline(cmd), flush=True)
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def ensure_assignment() -> None:
    """Fail early if a course lacks an asset mapping."""
    course_slugs = {course["slug"] for course in COURSES}
    asset_slugs = set(ASSETS)
    missing = sorted(course_slugs - asset_slugs)
    extra = sorted(asset_slugs - course_slugs)
    if missing or extra:
        raise SystemExit(f"asset_catalog mismatch: missing={missing}, extra={extra}")


def safe_rmtree(path: Path) -> None:
    """Remove a tree, clearing read-only bits that Windows Git packs sometimes keep."""
    def onexc(function, filename, error):  # noqa: ANN001 - shutil callback signature
        try:
            os.chmod(filename, stat.S_IWRITE)
            function(filename)
        except Exception:
            raise error
    shutil.rmtree(path, onexc=onexc)


def code_target(slug: str, item: dict) -> Path:
    return course_dir(slug) / "code" / item["dir"]


def code_ready(slug: str, item: dict) -> bool:
    """True only when a clone has a usable working tree, not just a .git stub."""
    target = code_target(slug, item)
    if not target.exists():
        return False
    sparse = item.get("sparse") or []
    if sparse:
        return all((target / path).exists() for path in sparse)
    return any(child.name != ".git" for child in target.iterdir())


def weight_target(slug: str, item: dict) -> Path:
    return course_dir(slug) / "weights" / item["local"]


def clone_code(slug: str, item: dict, *, force: bool = False) -> bool:
    """Shallow-clone one PyTorch implementation into the course directory."""
    target = code_target(slug, item)
    if code_ready(slug, item) and not force:
        print(f"[skip] code exists: {target}")
        return True
    if target.exists() and (force or not code_ready(slug, item)):
        print(f"[clean] removing incomplete clone: {target}")
        safe_rmtree(target)

    target.parent.mkdir(parents=True, exist_ok=True)
    repo_url = f"https://github.com/{item['repo']}.git"
    cmd = [
        "git",
        "-c",
        "http.proxy=",
        "-c",
        "https.proxy=",
        "clone",
        "--depth",
        "1",
        "--single-branch",
        "--quiet",
    ]
    if item.get("sparse"):
        cmd.extend(["--filter=blob:none", "--sparse"])
    cmd.extend([repo_url, str(target)])

    try:
        result = run(cmd)
    except subprocess.TimeoutExpired:
        print(f"[fail] clone timeout: {item['repo']}")
        return False
    if result.returncode != 0:
        print(f"[fail] clone {item['repo']}: {result.stderr.strip()}")
        return False

    if item.get("sparse"):
        try:
            sparse_result = run(
                [
                    "git",
                    "-C",
                    str(target),
                    "-c",
                    "http.proxy=",
                    "-c",
                    "https.proxy=",
                    "sparse-checkout",
                    "set",
                    *item["sparse"],
                ]
            )
            if sparse_result.returncode != 0:
                print(f"[fail] sparse checkout {item['repo']}: {sparse_result.stderr.strip()}")
                return False
            checkout = run(
                [
                    "git",
                    "-C",
                    str(target),
                    "-c",
                    "http.proxy=",
                    "-c",
                    "https.proxy=",
                    "checkout",
                ]
            )
            if checkout.returncode != 0:
                print(f"[fail] checkout {item['repo']}: {checkout.stderr.strip()}")
                return False
        except subprocess.TimeoutExpired:
            print(f"[fail] sparse checkout timeout: {item['repo']}")
            return False

    print(f"[ok] cloned {item['repo']} -> {target}", flush=True)
    return True


def write_code_sources(slug: str) -> None:
    """Write a provenance note for the vendored reference code."""
    code_dir = course_dir(slug) / "code"
    if not code_dir.exists():
        return
    lines = ["# 本课 PyTorch 源码", ""]
    for item in ASSETS[slug]["code"]:
        target = code_dir / item["dir"]
        status = "已纳入 Git" if target.exists() else "未找到"
        try:
            commit = subprocess.run(
                ["git", "-C", str(target), "rev-parse", "--short", "HEAD"],
                text=True,
                capture_output=True,
                timeout=20,
            ).stdout.strip()
        except Exception:
            commit = ""
        lines.append(
            f"- [{item['repo']}](https://github.com/{item['repo']}) — {item['kind']} — {status}"
            + (f" — commit `{commit}`" if commit else "")
        )
        if item.get("note"):
            lines.append(f"  - {item['note']}")
        lines.append(f"  - 本地路径：`{target.relative_to(ROOT)}`")
    if not ASSETS[slug]["code"]:
        lines.append("本课没有独立可克隆的 PyTorch 实现。")
    reference = code_dir / "reference.py"
    if reference.exists():
        lines.append("")
        lines.append("## 离线参考实现")
        lines.append("")
        lines.append(
            "- `code/reference.py`：本仓库为离线环境编写的可运行 PyTorch 参考实现，"
            "用于和 `impl/core.py` 对照阅读。它不是上游仓库的替代品；"
            "上游源码和 commit 仍以上面的链接为准。"
        )
    (code_dir / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def download_paper(slug: str, course: dict, *, force: bool = False) -> bool:
    """Download the arXiv PDF into the course's paper/ directory."""
    paper_dir = course_dir(slug) / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    destination = paper_dir / "paper.pdf"
    if destination.exists() and destination.stat().st_size > 20_000 and not force:
        print(f"[skip] paper exists: {destination}")
        return True

    url = f"https://arxiv.org/pdf/{course['arxiv']}"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 (multimodal-course)"})
    try:
        with urlopen(request, timeout=180) as response:
            data = response.read()
    except (HTTPError, URLError, TimeoutError) as exc:
        print(f"[fail] paper {course['arxiv']}: {exc}")
        return False
    if not data.startswith(b"%PDF"):
        print(f"[fail] paper {course['arxiv']} did not return a PDF (first bytes={data[:16]!r})")
        return False
    destination.write_bytes(data)
    print(f"[ok] paper {course['arxiv']} -> {destination} ({len(data) / 1_000_000:.1f} MB)", flush=True)
    return True


def has_weight_files(path: Path) -> bool:
    if not path.exists():
        return False
    for candidate in path.rglob("*"):
        if candidate.is_file() and candidate.suffix.lower() in {".safetensors", ".bin", ".pt", ".pth"}:
            return True
    return False


def download_weight(slug: str, item: dict, *, force: bool = False, include_skipped: bool = False) -> str:
    """Download one HF repo locally; return a short status string."""
    if not item.get("download") and not include_skipped:
        return "未下载（默认跳过）"
    target = weight_target(slug, item)
    if has_weight_files(target) and not force:
        print(f"[skip] weights exist: {target}")
        return "已下载"
    if HfApi is None or snapshot_download is None:
        print("[fail] huggingface_hub is not available")
        return "失败：缺少 huggingface_hub"
    if target.exists() and force:
        safe_rmtree(target)

    try:
        info = HfApi().model_info(item["repo"], files_metadata=True)
    except Exception as exc:
        print(f"[fail] model_info {item['repo']}: {exc}")
        return f"失败：{type(exc).__name__}"

    if getattr(info, "gated", False) not in (False, None):
        print(f"[skip] gated model: {item['repo']} (gated={getattr(info, 'gated', None)})")
        return "未下载（gated）"

    siblings = info.siblings or []
    have_safetensors = any((getattr(s, "rfilename", "") or "").endswith(".safetensors") for s in siblings)
    ignore_patterns = ["*.bin"] if have_safetensors else None
    target.mkdir(parents=True, exist_ok=True)

    try:
        snapshot_download(
            repo_id=item["repo"],
            local_dir=str(target),
            ignore_patterns=ignore_patterns,
        )
    except Exception as exc:
        print(f"[fail] weights {item['repo']}: {exc}")
        return f"失败：{type(exc).__name__}"
    print(f"[ok] weights {item['repo']} -> {target}", flush=True)
    return "已下载"


def write_weight_sources(slug: str, statuses: dict[str, str]) -> None:
    weights_dir = course_dir(slug) / "weights"
    if not weights_dir.exists():
        return
    lines = ["# 本课权重", ""]
    for item in ASSETS[slug]["weights"]:
        status = statuses.get(item["repo"], "未下载")
        lines.append(f"- [{item['repo']}](https://huggingface.co/{item['repo']}) — {status}")
        if item.get("note"):
            lines.append(f"  - {item['note']}")
        lines.append(f"  - 本地路径：`{weight_target(slug, item).relative_to(ROOT)}`")
    if ASSETS[slug].get("weights_note"):
        lines.append(f"- 说明：{ASSETS[slug]['weights_note']}")
    if not ASSETS[slug]["weights"]:
        lines.append("本课没有可直接下载的 Hugging Face 权重。")
    (weights_dir / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_paper_readme(slug: str, course: dict) -> None:
    """Create a tracked reading page; PDF itself remains local/gitignored."""
    paper_dir = course_dir(slug) / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    readme = paper_dir / "README.md"
    if readme.exists():
        return
    pdf = paper_dir / "paper.pdf"
    lines = [
        f"# {course['topic']} · 论文原文",
        "",
        f"- 标题：{course['title']}",
        f"- 作者：{course['authors']}",
        f"- 发表：{course['venue']}（{course['year']}）",
        f"- arXiv：<https://arxiv.org/abs/{course['arxiv']}>",
    ]
    if pdf.exists():
        lines.append("- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）")
    else:
        lines.append(
            "- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 "
            f"`python scripts/fetch_assets.py --only {slug} --papers`）"
        )
    lines.append("")
    lines.append("## 阅读提示")
    lines.append("")
    lines.append("- 先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`。")
    lines.append("- 扩展论文、官方代码和更多资料见课程 README 的“扩展论文”和“官方资源”。")
    lines.append("")
    readme.write_text("\n".join(lines), encoding="utf-8")


def code_status(slug: str, item: dict) -> str:
    return "已纳入 Git" if code_target(slug, item).exists() else "待补齐"


def paper_status(slug: str) -> str:
    pdf = course_dir(slug) / "paper" / "paper.pdf"
    return "已下载" if pdf.exists() and pdf.stat().st_size > 20_000 else "待下载"


def weight_status(slug: str, item: dict) -> str:
    if has_weight_files(weight_target(slug, item)):
        return "已下载"
    if item.get("download"):
        return "待下载"
    return "未下载（默认跳过）"


def generate_assets_doc() -> None:
    """Write docs/assets.md with local status and upstream links."""
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 参考源码、权重与论文状态",
        "",
        "> `courses/<类型>/<NN>-<slug>/code/` 中的参考 PyTorch 源码已纳入 Git（保留上游 commit、LICENSE；为控制体积裁剪了图片、视频、PDF、权重和大体积数据）。",
        "> `courses/<类型>/<NN>-<slug>/weights/` 和 `courses/<类型>/<NN>-<slug>/paper/paper.pdf` 仍只保存在本地，不提交到 Git（体积与第三方许可原因）。",
        "> 此表由 `scripts/fetch_assets.py` 根据本地目录状态生成，上游链接是权威来源。",
        "",
        "## 路径约定",
        "",
        "- 课程目录：`courses/<required|electives|case-library>/<类型>/<NN>-<slug>/`",
        "- 源码：`courses/<类型>/<NN>-<slug>/code/<repo>/`",
        "- 权重：`courses/<类型>/<NN>-<slug>/weights/<model>/`",
        "- 论文：`courses/<类型>/<NN>-<slug>/paper/paper.pdf`",
        "",
        "## 总计",
        "",
    ]
    code_total = sum(len(v["code"]) for v in ASSETS.values())
    code_done = sum(
        1
        for slug, value in ASSETS.items()
        for item in value["code"]
        if code_target(slug, item).exists()
    )
    weight_total = sum(len(v["weights"]) for v in ASSETS.values())
    weight_selected = sum(1 for v in ASSETS.values() for item in v["weights"] if item.get("download"))
    weight_done = sum(1 for slug, v in ASSETS.items() for item in v["weights"] if has_weight_files(weight_target(slug, item)))
    paper_done = sum(1 for course in COURSES if paper_status(course["slug"]) == "已下载")
    hf_code_ready = (course_dir("kimi-vl") / "code" / "Kimi-VL-HF").exists()
    lines.extend(
        [
            f"- GitHub 参考源码：{code_done}/{code_total} 个仓库已纳入 Git",
            f"- 额外官方 HF 源码：Kimi-VL-HF（{'已纳入 Git' if hf_code_ready else '未找到'}）",
            f"- 权重：{weight_done}/{weight_total} 个已下载；其中 {weight_selected} 个标记为默认拉取",
            f"- 论文 PDF：{paper_done}/{len(COURSES)} 篇已下载",
            "",
            "## 逐课状态",
            "",
            "| # | 课程 | GitHub 参考源码 | 权重 | 论文 PDF |",
            "|---:|---|---|---|---|",
        ]
    )
    for course in ORDERED_COURSES:
        slug = course["slug"]
        asset = ASSETS[slug]
        code_parts = [
            f"[{item['repo']}](https://github.com/{item['repo']})（{code_status(slug, item)}）"
            for item in asset["code"]
        ]
        weight_parts = [
            f"[{item['repo']}](https://huggingface.co/{item['repo']})（{weight_status(slug, item)}）"
            for item in asset["weights"]
        ]
        code_cell = "<br>".join(code_parts) if code_parts else "—"
        weight_cell = "<br>".join(weight_parts) if weight_parts else "—"
        paper_cell = f"[{paper_status(slug)}](https://arxiv.org/abs/{course['arxiv']})"
        lines.append(
            "| "
            + " | ".join(
                [
                    course_code(course),
                    f"[{course['topic']}](../{course_route(slug)}/README.md)",
                    code_cell,
                    weight_cell,
                    paper_cell,
                ]
            )
            + " |"
        )
    lines.extend(["", "## 权重说明", ""])
    for course in COURSES:
        slug = course["slug"]
        note = ASSETS[slug].get("weights_note")
        if note:
            lines.append(f"- **{course['topic']}**：{note}")
    lines.extend(["", "## 使用方式", "", "```bash", "# 克隆所有 PyTorch 源码并下载论文", "python scripts/fetch_assets.py", "", "# 下载默认选中的小权重", "python scripts/fetch_assets.py --weights", "", "# 强制重下指定课程", "python scripts/fetch_assets.py --only vit --code --force", "```", ""])
    (docs_dir / "assets.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", action="store_true", help="clone PyTorch source repositories")
    parser.add_argument("--papers", action="store_true", help="download arXiv PDFs")
    parser.add_argument("--weights", action="store_true", help="download selected Hugging Face weights")
    parser.add_argument("--all-weights", action="store_true", help="include weights marked download=false")
    parser.add_argument("--docs-only", action="store_true", help="regenerate docs/assets.md only")
    parser.add_argument("--only", default="", help="comma-separated course slugs")
    parser.add_argument("--force", action="store_true", help="replace existing files")
    args = parser.parse_args()

    ensure_assignment()
    if not (args.code or args.papers or args.weights or args.docs_only):
        args.code = True
        args.papers = True
        args.docs_only = True

    selected = [item.strip() for item in args.only.split(",") if item.strip()]
    known = {course["slug"] for course in COURSES}
    unknown = sorted(set(selected) - known)
    if unknown:
        raise SystemExit(f"unknown course slug(s): {unknown}")
    selected_set = set(selected) if selected else known
    course_by_slug = {course["slug"]: course for course in COURSES}

    if args.code:
        for course in COURSES:
            slug = course["slug"]
            if slug not in selected_set:
                continue
            for item in ASSETS[slug]["code"]:
                clone_code(slug, item, force=args.force)
            write_code_sources(slug)

    if args.papers:
        for course in COURSES:
            slug = course["slug"]
            if slug not in selected_set:
                continue
            download_paper(slug, course, force=args.force)
            ensure_paper_readme(slug, course)

    if args.weights:
        for course in COURSES:
            slug = course["slug"]
            if slug not in selected_set:
                continue
            statuses = {}
            for item in ASSETS[slug]["weights"]:
                statuses[item["repo"]] = download_weight(
                    slug, item, force=args.force, include_skipped=args.all_weights
                )
            write_weight_sources(slug, statuses)

    for course in COURSES:
        ensure_paper_readme(course["slug"], course)
    generate_assets_doc()
    print("docs/assets.md updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
