# ColPali: Efficient Document Retrieval with Vision Language Models

> 中英双语精读材料 · 第 40 课 `40-colpali` · P2 · 检索与视频

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** ColPali: Efficient Document Retrieval with Vision Language Models
- **中文课程:** 第 40 课 · ColPali
- **Authors:** Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, Pierre Colombo
- **Venue / 发表:** ICLR 2025（2024）
- **arXiv:** [2407.01449](https://arxiv.org/abs/2407.01449)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Documents are visually rich structures that convey information through text, but also figures, page layouts, tables, or even fonts. Since modern retrieval systems mainly rely on the textual information they extract from document pages to index documents -often through lengthy and brittle processes-, they struggle to exploit key visual cues efficiently. This limits their capabilities in many practical document retrieval applications such as Retrieval Augmented Generation (RAG). To benchmark current systems on visually rich document retrieval, we introduce the Visual Document Retrieval Benchmark ViDoRe, composed of various page-level retrieval tasks spanning multiple domains, languages, and practical settings. The inherent complexity and performance shortcomings of modern systems motivate a new concept; doing document retrieval by directly embedding the images of the document pages. We release ColPali, a Vision Language Model trained to produce high-quality multi-vector embeddings from images of document pages. Combined with a late interaction matching mechanism, ColPali largely outperforms modern document retrieval pipelines while being drastically simpler, faster and end-to-end trainable. We release models, data, code and benchmarks under open licenses at https://hf.co/vidore.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

由于现代检索系统主要依靠从文件页到索引文件的文字信息,通常通过冗长和简便的流程,因此它们很难有效地利用关键视觉提示。这限制了它们在许多实用的文件检索应用程序中的能力,如检索增强一代(RAG)等。为了对视觉丰富文件检索的现有系统进行基准 ViDoRe,我们引入了视觉文件检索基准(ViDoRe),其中包括各种页面级检索任务,涵盖多个领域、语言和实际设置。现代系统固有的复杂性和性能缺陷促使产生了新的概念;通过直接嵌入文件页面图像来检索文件。我们发布了ColPali, 一种经过培训的愿景语言模型,能够从文件页面图像中产生高质量的多功能嵌入。结合一种晚期互动匹配机制,ColPali基本上超越了现代文件检索管道,同时快速、快速和端到端可培训。我们在 https://fh.covire 公开许可下释放模型、数据、代码和基准。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** ColPali 不做 OCR、也不做文本解析，直接把文档页图像编码成多向量表示，用 late interaction 做检索；非常贴合后端/检索工程背景。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 一个文档页不压成单个向量，而是保留 64 个 patch 向量；一个 query 也保留 5 个词 token 向量。检索分数是：每个 query token 在 64 个 patch 中取最大相似度，再对所有 query token 求和。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| late interaction | 后交互 | query 与文档都保留多向量，按 token 做细粒度匹配。 |
| retrieval | 检索 | 从候选库中找出与查询最相关的文档或图像。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
文档图像 (B,3,32,32)
  → Conv2d(kernel=4,stride=4) → 64 patch token
  → + patch 位置 → Transformer × 1 → LayerNorm
  → 每个 patch 独立 L2 归一化 → doc (B,64,64)

query prompt "a photo of a {class}"
  → 5 个词 token embedding + query 位置 → LayerNorm
  → 每个 token 独立 L2 归一化 → query (B,5,64)

MaxSim: for each query token l: max over document patch n of dot(q_l, d_n)
score = sum_l max_n q_l·d_n
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** R@1, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
RESULT late_q2d=0.3000 late_d2q=0.2871 mean_q2d=0.3000 mean_d2q=0.1465 elapsed=17.79s
```

**中文结果解读：**

- MaxSim 的 doc→query R@1 明显高于 mean-pool 基线（28.71% vs 14.65%），说明保留 patch 多向量能保留细粒度匹配能力；
- query→doc 指标受多张同类图影响，top-1 落在正确类别即算命中，两种方法都为 30%；
- 本课最大相似度检索是在 512 张图、10 条短 query 上的玩具测试，不能代表大规模文档检索性能；
- mean-pool 基线是同一套训练后表征的 post-hoc 比较，不是单独训练的强基线。

**局限与差异 / Limitations & differences：**

- 官方 ColPali 使用真实文档页、视觉语言 backbone、大规模图文对和训练数据；
- 本课把 CIFAR 图像当作文档页，query 是词级短 prompt，不是 OCR 后的真实检索 query；
- 没有实现真实文档 PDF 渲染、ColBERT 多向量索引或近似最近邻；
- 但保留了“多向量 patch + query token + MaxSim”的核心数据流。

本地官方代码：`courses/40-colpali/code/colpali/`；项目：<https://github.com/illuin-tech/colpali>。

## 7. Reading Questions / 读后问题

1. ColPali 为什么把文档页当图像而不是先 OCR 成文本？
2. late interaction（MaxSim）如何计算 query token 与文档 patch 的相似度？
3. 多向量检索比单向量检索多付出什么存储/计算成本？
4. 如何训练 ColPali 的检索目标？
5. 在 RAG 系统里，ColPali 适合放在哪一段？

## 8. Links / 相关链接

- [本课 README](../README.md)
- [实现说明](../impl/README.md)
- [核心实现](../impl/core.py)
- [运行脚本](../impl/run.py)
- [真实结果](../impl/results.md)
- [论文元数据](README.md)
- [论文原文与中英对照策略](../../../docs/paper-bilingual-policy.md)
- [课程总览](../../README.md)

返回 [课程 README](../README.md) · [课程总览](../../README.md)。
