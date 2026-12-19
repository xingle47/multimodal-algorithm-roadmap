# How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites

> 中英双语精读材料 · 第 16 课 `16-internvl-1.5` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites
- **中文课程:** 第 16 课 · InternVL 1.5
- **Authors:** Zhe Chen, Weiyun Wang 等（InternVL Team）
- **Venue / 发表:** arXiv preprint / 技术报告（2024）
- **arXiv:** [2404.16821](https://arxiv.org/abs/2404.16821)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

In this report, we introduce InternVL 1.5, an open-source multimodal large language model (MLLM) to bridge the capability gap between open-source and proprietary commercial models in multimodal understanding. We introduce three simple improvements: (1) Strong Vision Encoder: we explored a continuous learning strategy for the large-scale vision foundation model -- InternViT-6B, boosting its visual understanding capabilities, and making it can be transferred and reused in different LLMs. (2) Dynamic High-Resolution: we divide images into tiles ranging from 1 to 40 of 448$\times$448 pixels according to the aspect ratio and resolution of the input images, which supports up to 4K resolution input. (3) High-Quality Bilingual Dataset: we carefully collected a high-quality bilingual dataset that covers common scenes, document images, and annotated them with English and Chinese question-answer pairs, significantly enhancing performance in OCR- and Chinese-related tasks. We evaluate InternVL 1.5 through a series of benchmarks and comparative studies. Compared to both open-source and proprietary models, InternVL 1.5 shows competitive performance, achieving state-of-the-art results in 8 of 18 benchmarks. Code has been released at https://github.com/OpenGVLab/InternVL.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

在本报告中,我们引入了开放源码多式联运大语言模型InternVL 1.5,即开放源码的多式联运大语言模型(MLLMM),以弥合在多式联运理解中开放源码和专有商业模型之间的能力差距。我们引入了三个简单的改进:(1) 强烈的愿景编码器:我们探索了大规模愿景基础模型 -- -- InternViT-6B的持续学习战略,提高了其视觉理解能力,并使其能够在不同LLMs中转让和再利用。 (2) 动态高分辨率:我们根据投入图像的方位比和分辨率,将图像分为1至40美元,即448美元,448比索。 支持4K分辨率输入。 (3) 高质量双语数据集:我们仔细收集了包含共同场景、文件图像的高质量双语数据集,并以英语和中文问答配对作附加说明,大大提高了与OCR-和中文有关的任务的绩效。我们通过一系列基准和比较研究对InternVL 1.5进行评价。与公开源和专利模型相比,InnVL 1.5展示了公开性业绩,在18/ODL标准中实现了竞争力。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** 这篇报告系统展示了开源模型如何缩小与 GPT-4V 的差距，动态高分辨率输入是其中最值得关注的工程点。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 高分辨率图像如果直接编码，视觉 token 会很多。InternVL 1.5 把图像切成多个 tile，再附上一张缩略图，并用 pixel shuffle / pixel unshuffle 类操作把相邻特征折叠，减少 token 数。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| OCR | 光学字符识别 | 从图像中识别文本字符。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |
| multimodal large language model (MLLM) | 多模态大语言模型 | 以 LLM 为骨干并接入视觉等模态的模型。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → DynamicTiler:
      2x2 个 16x16 tile
      + 1 张 16x16 thumbnail
      → (5B,3,16,16)
  → TileEncoder:
      Conv stride2 × 2          (5B,32,4,4)
      PixelUnshuffle(2)         (5B,128,2,2)   # token 数 16 → 4，减少 4 倍
      mean over spatial         (5B,128)
      Linear(128,64)            (5B,64)
  → 每张图对 5 个 crop 特征求平均 → (B,64)
  → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.8763 test_acc=0.3672 elapsed=16.54s
```

**中文结果解读：**

- 19k 参数的小模型在 tile + thumbnail 输入上能学习，最终准确率 36.72%，最高单轮 45.31%。
- 15 个 epoch 后出现过拟合：训练 loss 1.0992，测试 loss 1.8763。
- 本实验没有 OCR / 文档数据，所以不能体现 InternVL 1.5 在高分辨率文本任务上的优势；它验证的是 tile、thumbnail 和 token 压缩的接口。

**局限与差异 / Limitations & differences：**

- 官方使用 InternViT、448×448 tile、最多 12 个 tile 和全局缩略图；
- 官方视觉 token 压缩与 LLM 对齐一起训练；
- 本课用 16×16 tile、共享小 CNN 和分类头；
- 官方使用大规模 OCR/图表数据，本课仅用 CIFAR。

本地官方代码：`courses/16-internvl-1.5/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 7. Reading Questions / 读后问题

1. 动态高分辨率输入如何把大图切成 tile？
2. 像素重排 / visual token 压缩如何影响质量与速度？
3. 为什么高质量 OCR 数据对 VLM 如此关键？
4. InternVL 1.5 与 GPT-4V 的差距体现在哪些评测？
5. 多图/视频输入如何组织？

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
