# BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation

> 中英双语精读材料 · 第 6 课 `06-blip` · P1 · 跨模态基础

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation
- **中文课程:** 第 6 课 · BLIP
- **Authors:** Junnan Li, Dongxu Li, Caiming Xiong, Steven Hoi
- **Venue / 发表:** ICML 2022（2022）
- **arXiv:** [2201.12086](https://arxiv.org/abs/2201.12086)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Vision-Language Pre-training (VLP) has advanced the performance for many vision-language tasks. However, most existing pre-trained models only excel in either understanding-based tasks or generation-based tasks. Furthermore, performance improvement has been largely achieved by scaling up the dataset with noisy image-text pairs collected from the web, which is a suboptimal source of supervision. In this paper, we propose BLIP, a new VLP framework which transfers flexibly to both vision-language understanding and generation tasks. BLIP effectively utilizes the noisy web data by bootstrapping the captions, where a captioner generates synthetic captions and a filter removes the noisy ones. We achieve state-of-the-art results on a wide range of vision-language tasks, such as image-text retrieval (+2.7% in average recall@1), image captioning (+2.8% in CIDEr), and VQA (+1.6% in VQA score). BLIP also demonstrates strong generalization ability when directly transferred to video-language tasks in a zero-shot manner. Code, models, and datasets are released at https://github.com/salesforce/BLIP.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

视力-语言培训前(VLP)提高了许多视觉语言任务的业绩。然而,大多数现有的预先培训模式仅优于基于理解的任务或基于下一代的任务。此外,通过扩大从网上收集的热声图像-文本配对数据集(这是次最佳的监督来源),业绩改进在很大程度上已经实现。在本文中,我们提议BLIP,这是一个新的视觉语言框架,可灵活地向视觉语言理解和生成任务转移。BLIP通过对标题进行跟踪,有效地利用吵闹的网络数据,让标题产生合成字幕和过滤器消除噪音。我们在广泛的视觉语言任务上取得了最先进的成果,例如图像-文字检索(平均回溯+2.7%@1)、图像字幕(CIDER+2.8%)和VQA(VQA分为+1.6%)。 BLIP还展示了在以零发方式直接转移到视频语言任务时的强大概括能力。我们实现了代码、模型和数据设置,在 https://gith/Bserasionals上发布。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** BLIP 用统一框架同时做理解与生成，并通过 CapFilt 自举数据。它连接了 CLIP 式对比学习和生成式 VLM。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** BLIP 要同时做三件事：ITC（对比学习）、ITM（图文匹配）和 LM（图像条件下的文本生成）。本课先实现 **ITM**，因为它集中体现了 BLIP 的关键结构：文本要能够“看”图像。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| pretraining | 预训练 | 在大规模数据上用通用目标先训练基础模型。 |
| captioning | 图像描述生成 | 输入图像并生成自然语言描述。 |
| visual question answering | 视觉问答 | 根据图像内容回答问题。 |
| retrieval | 检索 | 从候选库中找出与查询最相关的文档或图像。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → ImageEncoder                   (B,64,64)  # 64 个图像 token
文本 (B,L)
  → TextEncoder + [CLS]             (B,L+1,64)
  → 文本自注意力
  → 文本→图像交叉注意力
  → [CLS] → Linear(64,1)            (B,)       # 匹配 logit
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final ranking_acc=0.2520 elapsed=2.64s
```

**中文结果解读：**

- 准确率从接近随机提升到 25.2%，说明 ITM 分支确实学到了图文匹配信号。
- 25.2% 还很低，原因包括：图像编码器从零训练、文本编码器很简单、只用了 400 步、训练目标是二分类而不是 10 类检索。
- 这也正好说明：BLIP 原论文的强性能不是来自单个 ITM 分支，而是 ITC + ITM + LM 联合预训练、大规模数据和硬负样本挖掘。

**局限与差异 / Limitations & differences：**

本仓库是教学最小实现，规模与完整论文不同。

## 7. Reading Questions / 读后问题

1. BLIP 的 ITC、ITM、LM 三个训练目标分别是什么？
2. 编码器-解码器结构如何同时服务检索和生成？
3. CapFilt 中的 Captioner 和 Filter 各做什么？
4. BLIP 与 CLIP 的目标函数和模型结构差异是什么？
5. 为什么数据清洗对多模态预训练重要？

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
