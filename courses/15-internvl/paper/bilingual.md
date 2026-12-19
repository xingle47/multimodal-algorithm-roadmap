# InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks

> 中英双语精读材料 · 第 15 课 `15-internvl` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks
- **中文课程:** 第 15 课 · InternVL
- **Authors:** Zhe Chen 等（OpenGVLab / Shanghai AI Laboratory）
- **Venue / 发表:** CVPR 2024 (Oral)（2024）
- **arXiv:** [2312.14238](https://arxiv.org/abs/2312.14238)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

The exponential growth of large language models (LLMs) has opened up numerous possibilities for multimodal AGI systems. However, the progress in vision and vision-language foundation models, which are also critical elements of multi-modal AGI, has not kept pace with LLMs. In this work, we design a large-scale vision-language foundation model (InternVL), which scales up the vision foundation model to 6 billion parameters and progressively aligns it with the LLM, using web-scale image-text data from various sources. This model can be broadly applied to and achieve state-of-the-art performance on 32 generic visual-linguistic benchmarks including visual perception tasks such as image-level or pixel-level recognition, vision-language tasks such as zero-shot image/video classification, zero-shot image/video-text retrieval, and link with LLMs to create multi-modal dialogue systems. It has powerful visual capabilities and can be a good alternative to the ViT-22B. We hope that our research could contribute to the development of multi-modal large models. Code and models are available at https://github.com/OpenGVLab/InternVL.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

大型语言模型(LLMS)的指数增长为多式AGI系统开辟了许多可能性,但是,愿景和愿景语言基础模型(也是多式AGI的基本要素)的进展与LMS没有跟上。在这项工作中,我们设计了一个大型愿景语言基础模型(InternVL),将愿景基础模型扩大至60亿参数,并逐步与LLM系统相匹配,使用各种来源的网络规模图像文本数据,该模型可广泛应用于32个通用视觉语言基准并实现最先进的业绩,包括图像级别或像素水平的认知任务,如图像/视频分类、零发图像/视频文本检索等视觉语言任务,以及与LLMS建立多式对话系统的联系。该模型具有强大的视觉能力,可以成为VT-22B的良好替代方法。我们希望我们的研究能够广泛应用,并实现32个通用视觉语言基准的最新业绩,包括图像级别或像素水平的认知任务,如图像级别或像素水平的识别、图像语言任务,如零光照图像/录像分类、零发图像/图象-文字检索等,以及与LMs连接建立多式对话系统。它具有强大的视觉能力,并且可以成为VTF22B的良好替代方法。我们希望。我们希望研究可以促进多式大模型的发展。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** InternVL 把视觉编码器放大到 6B 级别，并系统研究视觉基础模型与语言模型的对齐。它的问题意识和数据/训练配方值得读。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** InternVL 的代表性思路是：把视觉基础模型做大，再与语言模型对齐。本课用小 CNN 表示视觉编码器、用可学习 query 的交叉注意力表示 QLLaMA 式连接器，然后比较不同视觉宽度。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| vision transformer (ViT) | 视觉 Transformer | 把图像切成 patch 后作为序列建模的视觉骨干。 |
| retrieval | 检索 | 从候选库中找出与查询最相关的文档或图像。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → InternVisionEncoder(width)
      3 层卷积，输出 (B,64,4*width)
  → QLLaMAAligner
      可学习 queries (B,8,4*width)
      query 自注意力
      query → 图像 token 交叉注意力
      FFN
  → mean over queries              (B,4*width)
  → LayerNorm → Linear(4*width,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final width=16 test_loss=1.6593 test_acc=0.3828 elapsed=17.19s
final width=32 test_loss=1.7578 test_acc=0.3672 elapsed=1.79s
```

**中文结果解读：**

- 更宽的模型参数约是 4 倍，但测试准确率没有提升，反而略低；
- 这说明“放大模型”不能替代数据和预训练；
- InternVL 论文中的 6B 视觉编码器是在大规模视觉数据上训练的，和本课 2048 张 CIFAR 图完全不同；
- QLLaMA 对齐器和分类头能运行，说明视觉 token → query token 的对齐接口成立。

> 计时提示：同一进程内第一次训练会承担 CUDA/内核初始化开销，因此 width=16 的 17.19s 和 width=32 的 1.79s 不适合直接比较速度；这里重要的是准确率与参数量。

**局限与差异 / Limitations & differences：**

- 官方 InternVL 使用 6B 视觉编码器和 LLM；
- 本实验只用小 CNN 和一个查询对齐器；
- 官方有大规模多任务数据和对齐训练；本实验用 CIFAR 分类验证接口；
- 官方还包括高分辨率处理和多阶段训练，本实验未实现。

本地官方代码：`courses/15-internvl/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 7. Reading Questions / 读后问题

1. InternVL 为什么把视觉编码器做到 6B？缩放视觉侧有什么收益和代价？
2. 视觉编码器和 LLM 如何对齐？
3. InternVL 在 OCR、图表和文档任务上的优势来自哪里？
4. 与 CLIP、BLIP-2、LLaVA 相比，它的训练目标是什么？
5. 大视觉编码器的推理成本如何控制？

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
