"""Generate paper/bilingual.md for every course.

Sources:
- authoritative course metadata: scripts/course_catalog.py
- English abstracts: arXiv API (cached under .cache/)
- Chinese abstracts: local MarianMT en->zh translation when --translate is given;
  otherwise a Chinese guide-summary from the existing course docs
- reading guide and key-term tables: generated from the current repo docs

Run:
    python scripts/generate_bilingual.py --translate
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from course_catalog import COURSES  # noqa: E402

CACHE_PATH = ROOT / ".cache" / "bilingual_cache.json"

TERMS = [
    ("late interaction", "后交互", "query 与文档都保留多向量，按 token 做细粒度匹配。", ("late interaction", "late-interaction")),
    ("MaxSim", "MaxSim", "每个 query 向量对文档 patch 取最大相似度，再对所有 query token 求和。", ("maxsim", "max sim", "max-sim")),
    ("TMRoPE / M-RoPE", "多模态旋转位置编码", "在时间、高度、宽度等维度上扩展的旋转位置编码。", ("tmrope", "m-rope", "mrope")),
    ("mixture of experts (MoE)", "混合专家", "多个专家子网络配合路由器的稀疏结构。", ("mixture of experts", "mixture-of-experts", "moe")),
    ("vector quantization (VQ)", "向量量化", "将连续表征映射到有限码本中的离散 token。", ("vector quantization", "vector-quantized", "codebook", "vq")),
    ("discrete diffusion", "离散扩散", "在离散 token 上做掩码/去噪的生成建模。", ("diffusion",)),
    ("prefix-LM", "前缀语言模型", "前缀双向、后缀因果的混合注意力建模方式。", ("prefix-lm", "prefix lm")),
    ("LoRA", "LoRA", "冻结主干、只训练低秩适配矩阵的高效微调方法。", ("lora",)),
    ("InfoNCE", "InfoNCE 损失", "基于 softmax 全局归一化的对比损失。", ("infonce", "info-nce")),
    ("sigmoid loss", "sigmoid 损失", "把全局 softmax 替换为逐对二分类的对比损失。", ("sigmoid loss", "sigmoid")),
    ("visual grounding", "视觉定位", "将文本短语对应到图像中的区域或对象。", ("grounding", "visual grounding")),
    ("OCR", "光学字符识别", "从图像中识别文本字符。", ("ocr", "optical character recognition")),
    ("segmentation", "图像分割", "为图像区域或像素生成掩码。", ("segmentation", "segmented")),
    ("object detection", "目标检测", "预测目标类别和边界框。", ("object detection",)),
    ("vision transformer (ViT)", "视觉 Transformer", "把图像切成 patch 后作为序列建模的视觉骨干。", ("vision transformer", "vit")),
    ("sequence-to-sequence", "序列到序列", "编码器-解码器把输入序列映射成输出序列。", ("sequence-to-sequence", "seq2seq")),
    ("cross-attention", "交叉注意力", "query 来自一个模态，key/value 来自另一个模态。", ("cross-attention", "cross attention")),
    ("vision encoder", "视觉编码器", "把图像/视频帧映射成视觉 token 的网络。", ("vision encoder", "visual encoder", "vision backbone")),
    ("projector", "投影器", "把视觉特征映射到语言模型空间和维度的模块。", ("projector", "projection layer", "connector")),
    ("visual token", "视觉 token", "图像 patch 或区域经视觉编码器得到的 token。", ("visual token", "visual tokens")),
    ("contrastive learning", "对比学习", "拉近正样本、推远负样本的表示学习方式。", ("contrastive",)),
    ("instruction tuning", "指令微调", "使用指令—响应对训练模型遵循任务描述。", ("instruction tuning", "instruction-tuned")),
    ("fine-tuning", "微调", "在预训练模型上针对下游任务继续训练。", ("fine-tuning", "fine-tuned", "finetuning")),
    ("pretraining", "预训练", "在大规模数据上用通用目标先训练基础模型。", ("pretraining", "pre-training", "pretrain")),
    ("captioning", "图像描述生成", "输入图像并生成自然语言描述。", ("captioning", "caption")),
    ("visual question answering", "视觉问答", "根据图像内容回答问题。", ("visual question answering", "vqa")),
    ("retrieval", "检索", "从候选库中找出与查询最相关的文档或图像。", ("retrieval", "retrieve")),
    ("benchmark", "评测基准", "用于比较模型能力的固定数据集、指标和协议。", ("benchmark", "benchmarks")),
    ("autoregressive", "自回归", "按顺序根据前文预测下一个 token。", ("autoregressive", "auto-regressive")),
    ("vision-language model (VLM)", "视觉语言模型", "同时处理视觉与文本输入的模型。", ("vision-language model", "vision language model", "vlm")),
    ("large language model (LLM)", "大语言模型", "用于文本生成与理解的大规模语言模型。", ("large language model", "llm")),
    ("multimodal large language model (MLLM)", "多模态大语言模型", "以 LLM 为骨干并接入视觉等模态的模型。", ("multimodal large language model", "mllm")),
    ("zero-shot", "零样本", "不在目标任务上训练，直接迁移评测。", ("zero-shot", "zero shot")),
    ("knowledge distillation", "知识蒸馏", "用教师模型的输出或中间特征指导学生模型。", ("distillation", "distill")),
    ("reinforcement learning", "强化学习", "通过奖励和策略优化训练模型行为。", ("reinforcement learning", "reinforcement")),
    ("causal mask", "因果掩码", "阻止 token 看到未来 token 的注意力掩码。", ("causal mask", "causal")),
    ("hallucination", "幻觉", "模型生成与图像或事实不一致的内容。", ("hallucination", "hallucinate")),
    ("alignment", "对齐", "让不同模态或模型的表示与行为保持一致。", ("alignment", "align")),
]

DEFAULT_TERMS = [
    "vision-language model (VLM)",
    "vision encoder",
    "visual token",
    "projector",
    "contrastive learning",
    "benchmark",
    "zero-shot",
]


def clean_inline(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def read_optional(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def find_section(text: str, *needles: str) -> str:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m and any(n in m.group(2) for n in needles):
            level = len(m.group(1))
            body = []
            for nxt in lines[i + 1 :]:
                m2 = re.match(r"^(#{1,6})\s+", nxt)
                if m2 and len(m2.group(1)) <= level:
                    break
                body.append(nxt)
            return "\n".join(body).strip()
    return ""


def find_flow(text: str) -> str:
    for block in re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S):
        if "→" in block or "->" in block or "⇒" in block:
            return block.strip()
    return ""


def result_snips(results_text: str) -> list[str]:
    lines: list[str] = []
    for block in re.findall(r"```[^\n]*\n(.*?)```", results_text, flags=re.S):
        for raw in block.splitlines():
            s = raw.strip()
            if not s:
                continue
            if "RESULT" in s or s.lower().startswith("final"):
                lines.append(s)
    if not lines:
        blocks = re.findall(r"```[^\n]*\n(.*?)```", results_text, flags=re.S)
        if blocks:
            tail = [ln.strip() for ln in blocks[-1].splitlines() if ln.strip()]
            if tail:
                lines = [tail[-1]]
    out: list[str] = []
    for line in lines:
        if line not in out:
            out.append(line)
    return out[-6:]


def dataset_metrics(impl_text: str, results_text: str) -> tuple[list[str], list[str]]:
    blob = (impl_text + "\n" + results_text).lower()
    datasets: list[str] = []
    metrics: list[str] = []
    if "cifar" in blob:
        datasets.append("CIFAR-10 tiny subset (2048 train / 512 test)")
    if "shakespeare" in blob:
        datasets.append("Tiny Shakespeare")
    if not datasets:
        datasets.append("small local dataset")
    if "test_acc" in blob or "accuracy" in blob or "acc=" in blob:
        metrics.append("accuracy")
    if "mse" in blob:
        metrics.append("MSE")
    if "r@1" in blob:
        metrics.append("R@1")
    if "perplexity" in blob:
        metrics.append("perplexity")
    if "loss" in blob:
        metrics.append("loss")
    if not metrics:
        metrics.append("task metric")
    return datasets, metrics


def select_terms(text: str) -> list[tuple[str, str, str, tuple[str, ...]]]:
    low = text.lower()
    selected: list[tuple[str, str, str, tuple[str, ...]]] = []
    for term in TERMS:
        if any(
            re.search(r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])", low)
            for alias in term[3]
        ):
            selected.append(term)
    names = {t[0] for t in selected}
    if len(selected) < 6:
        by_name = {t[0]: t for t in TERMS}
        for name in DEFAULT_TERMS:
            if name not in names:
                selected.append(by_name[name])
                names.add(name)
            if len(selected) >= 8:
                break
    return selected[:12]


def load_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"warning: cannot read cache: {exc}")
    return {"abstracts": {}, "translations": {}}


def save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_abstracts(cache: dict, ids: list[str]) -> None:
    abstracts: dict = cache.setdefault("abstracts", {})
    missing = [i for i in ids if i not in abstracts]
    if not missing:
        return
    ns = {"a": "http://www.w3.org/2005/Atom"}
    ua = "multimodal-learning-roadmap/1.0"
    curl = shutil.which("curl.exe") or shutil.which("curl")

    def fetch_one(aid: str):
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"id_list": aid, "max_results": 1}
        )
        try:
            if curl:
                proc = subprocess.run(
                    [curl, "-s", "-L", "--max-time", "40", "--retry", "2", "--retry-delay", "1", "-A", ua, url],
                    capture_output=True,
                    timeout=70,
                )
                xml_data = proc.stdout
            else:
                req = urllib.request.Request(url, headers={"User-Agent": ua})
                with urllib.request.urlopen(req, timeout=40) as response:
                    xml_data = response.read()
            text = xml_data.decode("utf-8", errors="replace")
            text = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)", "&amp;", text)
            root = ET.fromstring(text)
            entry = root.find("a:entry", ns)
            if entry is None:
                return aid, None, None
            base = re.sub(
                r"v\d+$",
                "",
                (entry.findtext("a:id", default="", namespaces=ns) or "").rsplit("/", 1)[-1],
            )
            title = clean_inline(entry.findtext("a:title", default="", namespaces=ns))
            summary = clean_inline(entry.findtext("a:summary", default="", namespaces=ns))
            return base or aid, title, summary
        except Exception as exc:
            print(f"warning: arXiv fetch failed for {aid}: {exc}")
            return aid, None, None

    with ThreadPoolExecutor(max_workers=3) as pool:
        for aid, title, summary in pool.map(fetch_one, missing):
            if summary:
                abstracts[aid] = {"title": title or "", "abstract": summary}
                print(f"abstract ok: {aid}")
            else:
                print(f"warning: no abstract for {aid}")
    save_cache(cache)


def translate_missing(cache: dict, abstracts: dict, ids: list[str]) -> None:
    translations: dict = cache.setdefault("translations", {})
    missing = [i for i in ids if i in abstracts and i not in translations]
    if not missing:
        return
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except Exception as exc:
        print(f"warning: translation dependencies unavailable: {exc}")
        return
    name = "Helsinki-NLP/opus-mt-en-zh"
    try:
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSeq2SeqLM.from_pretrained(name)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
    except Exception as exc:
        print(f"warning: translation model unavailable: {exc}")
        return
    for index, aid in enumerate(missing, start=1):
        try:
            text = abstracts[aid]["abstract"]
            batch = tokenizer([text], return_tensors="pt", truncation=True, max_length=512)
            batch = {key: val.to(device) for key, val in batch.items()}
            with torch.no_grad():
                generated = model.generate(
                    **batch, max_new_tokens=512, num_beams=4, early_stopping=True
                )
            translations[aid] = clean_inline(tokenizer.batch_decode(generated, skip_special_tokens=True)[0])
            if index % 5 == 0:
                save_cache(cache)
                print(f"translated {index}/{len(missing)}")
        except Exception as exc:
            print(f"warning: translation failed for {aid}: {exc}")
    save_cache(cache)


def render_doc(course: dict, index: int, abstract: str, zh_abstract: str, mt: bool) -> str:
    slug = course["slug"]
    title = course["title"]
    topic = course["topic"]
    stage = course["stage"]
    authors = course["authors"]
    venue = course["venue"]
    year = course["year"]
    arxiv = course["arxiv"]
    impl_readme_path = ROOT / "courses" / slug / "impl" / "README.md"
    results_path = ROOT / "courses" / slug / "impl" / "results.md"
    paper_dir = ROOT / "courses" / slug / "paper"
    paper_readme = paper_dir / "README.md"
    pdf_exists = (paper_dir / "paper.pdf").exists()
    impl_text = read_optional(impl_readme_path)
    results_text = read_optional(results_path)

    why = clean_inline(course.get("why", ""))
    idea = clean_inline(find_section(impl_text, "一句话理解"))
    explain = find_section(impl_text, "如何解释结果", "解释结果", "结果解读")
    diff = find_section(impl_text, "与官方实现的差异", "官方实现差异")
    flow = find_flow(impl_text)
    snips = result_snips(results_text)
    datasets, metrics = dataset_metrics(impl_text, results_text)
    terms = select_terms(title + " " + abstract)

    if not why:
        why = "（中文导读见课程 README。）"
    if not idea:
        idea = "（方法要点见实现说明。）"
    if not explain:
        explain = "详细结果解读见 `../impl/README.md` 和 `../impl/results.md`。"
    if not diff:
        diff = "本仓库是教学最小实现，规模与完整论文不同。"
    if not flow:
        flow = f"{topic} input → encoder / alignment / fusion → task head → output"

    zh_block = ""
    if mt and zh_abstract:
        zh_block = "> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。\n\n" + zh_abstract
    else:
        zh_block = (
            "> 未启用或未获取机器翻译时，以下为仓库整理的中文导读摘要（非逐句翻译）。\n\n"
            + why
            + "\n\n"
            + idea
        )

    lines: list[str] = [
        f"# {title}",
        "",
        f"> 中英双语精读材料 · 第 {index} 课 `{slug}` · {stage}",
        "",
        "> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，"
        "否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；"
        "完整英文原文见本地 `paper.pdf` 或 arXiv。",
        "",
        f"- **English title:** {title}",
        f"- **中文课程:** 第 {index} 课 · {topic}",
        f"- **Authors:** {authors}",
        f"- **Venue / 发表:** {venue}（{year}）",
        f"- **arXiv:** [{arxiv}](https://arxiv.org/abs/{arxiv})",
        f"- **Local PDF:** `paper/paper.pdf`（{'本地已下载，不入 Git' if pdf_exists else '尚未下载'}）",
        "",
        "## 2. Abstract / 摘要",
        "",
        "### English Abstract",
        "",
        abstract if abstract else "（未从 arXiv API 获取到摘要；请查看本地 PDF 或 arXiv 页面。）",
        "",
        "### 中文摘要",
        "",
        zh_block,
        "",
        "## 3. Section Guide / 逐节导读",
        "",
        "> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。"
        "英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。",
        "",
        "### Problem & Motivation / 问题与动机",
        "",
        "**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?",
        "",
        f"**中文解读：** {why}",
        "",
        "### Method & Architecture / 方法与架构",
        "",
        "**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?",
        "",
        f"**中文解读：** {idea}",
        "",
        "### Experiments & Evidence / 实验与证据",
        "",
        "**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?",
        "",
        f"**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。",
        "",
        "### Limitations & Scope / 局限与范围",
        "",
        "**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?",
        "",
        "**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。",
        "",
        "## 4. Key Terms / 关键术语",
        "",
        "| English term | 中文 | 说明 |",
        "|---|---|---|",
    ]
    for en, zh, desc, _ in terms:
        lines.append(f"| {en} | {zh} | {desc} |")
    lines.extend(
        [
            "",
            "## 5. Method Data Flow / 方法数据流",
            "",
            "> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。",
            "",
            "```text",
            flow,
            "```",
            "",
            "## 6. Results & Limitations / 结果与局限",
            "",
            f"**Datasets (EN):** {', '.join(datasets)}",
            "",
            f"**Metrics (EN):** {', '.join(metrics)}",
            "",
        ]
    )
    if snips:
        lines.extend(["**Mini-lab actual outputs / 本仓库实测输出（节选）:**", "", "```text"])
        lines.extend(snips)
        lines.extend(["```", ""])
    lines.extend(
        [
            "**中文结果解读：**",
            "",
            explain,
            "",
            "**局限与差异 / Limitations & differences：**",
            "",
            diff,
            "",
            "## 7. Reading Questions / 读后问题",
            "",
        ]
    )
    for qn, q in enumerate(course.get("questions", []), start=1):
        lines.append(f"{qn}. {q}")
    lines.extend(
        [
            "",
            "## 8. Links / 相关链接",
            "",
            "- [本课 README](../README.md)",
            "- [实现说明](../impl/README.md)",
            "- [核心实现](../impl/core.py)",
            "- [运行脚本](../impl/run.py)",
            "- [真实结果](../impl/results.md)",
            "- [论文元数据](README.md)" if paper_readme.exists() else "- 论文元数据页 `paper/README.md` 尚未生成",
            "- [论文原文与中英对照策略](../../../docs/paper-bilingual-policy.md)",
            "- [课程总览](../../README.md)",
            "",
            "返回 [课程 README](../README.md) · [课程总览](../../README.md)。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--translate", action="store_true", help="use local MarianMT to translate missing abstracts")
    args = parser.parse_args()
    cache = load_cache()
    ids = [course["arxiv"] for course in COURSES]
    fetch_abstracts(cache, ids)
    if args.translate:
        translate_missing(cache, cache.setdefault("abstracts", {}), ids)
    abstracts = cache.get("abstracts", {})
    translations = cache.get("translations", {})
    missing_abs = [i for i in ids if i not in abstracts]
    missing_zh = [i for i in ids if i not in translations]
    missing_flow: list[str] = []
    for index, course in enumerate(COURSES, start=1):
        slug = course["slug"]
        aid = course["arxiv"]
        abstract = abstracts.get(aid, {}).get("abstract", "")
        zh_abstract = translations.get(aid, "")
        mt = bool(zh_abstract)
        doc = render_doc(course, index, abstract, zh_abstract, mt)
        paper_dir = ROOT / "courses" / slug / "paper"
        paper_dir.mkdir(parents=True, exist_ok=True)
        (paper_dir / "bilingual.md").write_text(doc, encoding="utf-8")
        impl_text = read_optional(ROOT / "courses" / slug / "impl" / "README.md")
        if not find_flow(impl_text):
            missing_flow.append(slug)
    print(f"generated {len(COURSES)} bilingual docs")
    print(f"abstracts missing: {len(missing_abs)} {missing_abs[:5]}")
    print(f"translations available: {len(ids) - len(missing_zh)}/{len(ids)}, fallback summaries used: {len(missing_zh)}")
    print(f"data-flow blocks missing: {len(missing_flow)} {missing_flow[:5]}")


if __name__ == "__main__":
    main()
