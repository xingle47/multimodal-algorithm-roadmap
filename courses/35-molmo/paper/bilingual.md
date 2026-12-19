# Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models

> 中英双语精读材料 · 第 35 课 `35-molmo` · P2 · 设计与训练配方

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models
- **中文课程:** 第 35 课 · Molmo & PixMo
- **Authors:** Matt Deitke 等（Ai2 / Allen Institute for AI）
- **Venue / 发表:** CVPR 2025（2024）
- **arXiv:** [2409.17146](https://arxiv.org/abs/2409.17146)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Today's most advanced vision-language models (VLMs) remain proprietary. The strongest open-weight models rely heavily on synthetic data from proprietary VLMs to achieve good performance, effectively distilling these closed VLMs into open ones. As a result, the community has been missing foundational knowledge about how to build performant VLMs from scratch. We present Molmo, a new family of VLMs that are state-of-the-art in their class of openness. Our key contribution is a collection of new datasets called PixMo, including a dataset of highly detailed image captions for pre-training, a free-form image Q&A dataset for fine-tuning, and an innovative 2D pointing dataset, all collected without the use of external VLMs. The success of our approach relies on careful modeling choices, a well-tuned training pipeline, and, most critically, the quality of our newly collected datasets. Our best-in-class 72B model not only outperforms others in the class of open weight and data models, but also outperforms larger proprietary models including Claude 3.5 Sonnet, and Gemini 1.5 Pro and Flash, second only to GPT-4o based on both academic benchmarks and on a large human evaluation. Our model weights, new datasets, and source code are available at https://molmo.allenai.org/blog.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

今天最先进的视觉语言模型(VLMS)仍然是独有的。最强大的开放重量模型(VLMS)在很大程度上依赖专有VLMS的合成数据来取得良好的业绩,有效地将这些封闭的VLMs蒸馏成开放的。因此,社区一直缺乏如何从头开始建立性能VLMs的基本知识。我们向新的VLMs家族介绍一个在开放级别上最先进的VLMS新组合。我们的主要贡献是收集称为PixMo的新数据集,其中包括一套用于预培训的非常详细的图像说明数据集,一个用于微调的免费图像AA数据集,以及一个创新的2D指针数据集,所有这些数据集都是在没有使用外部VLMSMs的情况下收集的。我们的方法的成功取决于仔细的模型选择,一个完善的培训管道,以及(最重要的是)我们新收集的数据集的质量。我们最好的72B模型不仅超越了公开重量和数据模型类中的其他人,而且还超越了更大的专利模型模型,包括CLOD 3.5 Sonnet和GMIS的大规模数据评估。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Molmo/PixMo 把“开放权重 + 开放数据 + pointing 能力”放在一起，重点看如何不依赖闭源 VLM 生成数据，以及模型如何输出图像坐标。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** pointing 不是生成一段坐标文本，而是让模型直接输出图像中的位置。本课用一个小 CNN 编码图像，再分别用回归头输出 `(x,y)∈[0,1]²`，或用网格头对 16×16 个格子分类。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| fine-tuning | 微调 | 在预训练模型上针对下游任务继续训练。 |
| pretraining | 预训练 | 在大规模数据上用通用目标先训练基础模型。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 → ImageEncoder (小 CNN) → 64 维特征
  ├─ regression: Linear(64,2) → sigmoid → (x,y)
  └─ grid:       Linear(64,256) → 16×16 网格 logits → argmax → 格子中心坐标
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** task metric

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
RESULT mode=reg grid=16 params=56,642 norm_error=0.1205 pixel_error=3.86 elapsed=16.00s
RESULT mode=grid grid=16 params=73,152 norm_error=0.2024 pixel_error=6.48 elapsed=0.65s
```

**中文结果解读：**

- 回归头直接优化坐标，误差更低（3.86 像素）；
- 16×16 网格意味着每个格子约 2×2 像素，输出被离散化，并且网格头参数量更大，误差反而更高；
- 本课目标不是语义物体中心，而是亮度质心；它验证的是 pointing 输出接口和坐标监督，而不是 Molmo 的真实能力。

**局限与差异 / Limitations & differences：**

- 官方 Molmo 有 7B/70B 级模型、PixMo 大规模 point/pointing 数据和完整坐标 token 生成；
- 本课把 pointing 简化成小 CNN 的回归头或网格头；
- 没有实现文本指令条件、图像坐标 token 化、多点和多模态对话；
- 没有下载巨大权重，只验证结构和监督方式。

本地官方代码：`courses/35-molmo/code/molmo/`；项目：<https://github.com/allenai/molmo>。

## 7. Reading Questions / 读后问题

1. Molmo 与 PixMo 分别解决了“模型”与“数据”的什么问题？
2. pointing 输出是如何参数化的？和 grounding 的坐标文本有什么不同？
3. 完全开放的数据如何避免训练数据来自闭源模型？
4. Molmo 的视觉编码器和连接器设计是什么？
5. 开放数据在许可、清洗和评测上有什么额外成本？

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
