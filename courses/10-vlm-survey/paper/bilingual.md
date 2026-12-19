# An Introduction to Vision-Language Modeling

> 中英双语精读材料 · 第 10 课 `10-vlm-survey` · P1 · VLM 入门

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** An Introduction to Vision-Language Modeling
- **中文课程:** 第 10 课 · VLM 入门综述
- **Authors:** Florian Bordes, Richard Yuanzhe Pang, Anurag Ajay, Alexander C. Li, Adrien Bardes 等（Meta 及合作机构）
- **Venue / 发表:** arXiv preprint / 教程综述（2024）
- **arXiv:** [2405.17247](https://arxiv.org/abs/2405.17247)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Following the recent popularity of Large Language Models (LLMs), several attempts have been made to extend them to the visual domain. From having a visual assistant that could guide us through unfamiliar environments to generative models that produce images using only a high-level text description, the vision-language model (VLM) applications will significantly impact our relationship with technology. However, there are many challenges that need to be addressed to improve the reliability of those models. While language is discrete, vision evolves in a much higher dimensional space in which concepts cannot always be easily discretized. To better understand the mechanics behind mapping vision to language, we present this introduction to VLMs which we hope will help anyone who would like to enter the field. First, we introduce what VLMs are, how they work, and how to train them. Then, we present and discuss approaches to evaluate VLMs. Although this work primarily focuses on mapping images to language, we also discuss extending VLMs to videos.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

继最近大语言模型(LLMs)的普及之后,已多次尝试将其推广到视觉域。从拥有一位视觉助理可以指导我们通过不熟悉的环境,到只使用高层次文本描述制作图像的基因模型,视觉语言模型(VLM)应用将大大影响我们与技术的关系。然而,需要应对许多挑战来提高这些模型的可靠性。语言是独立的,但视觉在远为更高的维度空间中演变,其概念并不总是容易分解。为了更好地了解映像背后的仪学,我们向VLMs介绍这个图解,我们希望它能帮助任何愿意进入这个域的人。首先,我们介绍VLMs是什么,它们是如何工作的,以及如何训练它们。然后,我们介绍和讨论评估VLMs的方法。尽管这项工作主要侧重于将图像绘制成语言,但我们也讨论将VLMs扩大到视频。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** 先把领域地图搭起来：有哪些范式、常用任务、数据、训练目标和评测，哪些问题尚未解决。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 多模态模型要回答两件事：视觉信息怎么进入语言模型，以及图像和文本在哪一步交换信息。早期融合的做法是：图像 patch 和文本 token 都先变成 token，拼成一条序列，再一起做自注意力。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)             (B,64,64)
  → 加图像 modality embedding    (B,64,64)
文本 prompt (B,L)
  → 字符 embedding              (B,L,64)
  → 加文本 modality embedding    (B,L,64)
  → 拼接 [CLS] + 图像 token + 文本 token
  → 加位置编码
  → TransformerEncoderLayer
  → 取 [CLS] → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.6832 test_acc=0.3672 elapsed=17.28s
```

**中文结果解读：**

- 36.72% 高于随机 10%，说明图像 token 和联合 Transformer 能完成分类。
- 低于 ResNet/Swin 并不意外：Transformer 从零训练、只有一个 encoder layer、文本 prompt 恒定，早期融合没有预训练先验。
- 本实验的价值是验证“图像 token 和文本 token 的共同序列”这条数据流，而不是刷 CIFAR 精度。

**局限与差异 / Limitations & differences：**

本仓库是教学最小实现，规模与完整论文不同。

## 7. Reading Questions / 读后问题

1. 对比式、掩码式、生成式 VLM 的训练目标分别是什么？
2. 图像-文本预训练、视觉指令微调和多模态 RLHF 的关系是什么？
3. 常见多模态评测集覆盖了哪些能力？
4. VLM 的主要局限有哪些：幻觉、数据泄漏、评测偏差、分辨率？
5. 把 CLIP、BLIP、LLaVA 放进同一条技术演进线里，你能怎么讲？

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
