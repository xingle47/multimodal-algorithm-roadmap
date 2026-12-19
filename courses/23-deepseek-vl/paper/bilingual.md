# DeepSeek-VL: Towards Real-World Vision-Language Understanding

> 中英双语精读材料 · 第 23 课 `23-deepseek-vl` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** DeepSeek-VL: Towards Real-World Vision-Language Understanding
- **中文课程:** 第 23 课 · DeepSeek-VL
- **Authors:** Haoyu Lu, Wen Liu, Bo Zhang 等（DeepSeek-AI）
- **Venue / 发表:** arXiv preprint / 技术报告（2024）
- **arXiv:** [2403.05525](https://arxiv.org/abs/2403.05525)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We present DeepSeek-VL, an open-source Vision-Language (VL) Model designed for real-world vision and language understanding applications. Our approach is structured around three key dimensions: We strive to ensure our data is diverse, scalable, and extensively covers real-world scenarios including web screenshots, PDFs, OCR, charts, and knowledge-based content, aiming for a comprehensive representation of practical contexts. Further, we create a use case taxonomy from real user scenarios and construct an instruction tuning dataset accordingly. The fine-tuning with this dataset substantially improves the model's user experience in practical applications. Considering efficiency and the demands of most real-world scenarios, DeepSeek-VL incorporates a hybrid vision encoder that efficiently processes high-resolution images (1024 x 1024), while maintaining a relatively low computational overhead. This design choice ensures the model's ability to capture critical semantic and detailed information across various visual tasks. We posit that a proficient Vision-Language Model should, foremost, possess strong language abilities. To ensure the preservation of LLM capabilities during pretraining, we investigate an effective VL pretraining strategy by integrating LLM training from the beginning and carefully managing the competitive dynamics observed between vision and language modalities. The DeepSeek-VL family (both 1.3B and 7B models) showcases superior user experiences as a vision-language chatbot in real-world applications, achieving state-of-the-art or competitive performance across a wide range of visual-language benchmarks at the same model size while maintaining robust performance on language-centric benchmarks. We have made both 1.3B and 7B models publicly accessible to foster innovations based on this foundation model.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们提出了DeepSeek-VL, 一种为现实世界愿景和语言理解应用程序设计的开放源码视野语言模型(VL) 。我们的方法围绕三个关键层面构建:我们努力确保我们的数据多样化、可缩放,并广泛覆盖现实世界情景,包括网络截图、PDFs、OCR、图表和知识内容,目的是全面反映实际背景。此外,我们从真实用户情景中创建了一种使用案例分类,并相应地构建了一个指令调整数据集。对这个数据集的微调大大改进了模型用户在实际应用方面的经验。考虑到大多数现实世界情景的效率和需求,DeepSeek-VL包含一个混合的愿景编码器,高效处理高分辨率图像(1024 x 1024),同时保持相对较低的计算间接费用。这种设计选择确保模型能够从各种视觉任务模型中获取关键和详细的信息。我们假设一个精准的可读的视觉-语言模型应该最先保持强大的语言能力。从深度的LLM系统(LM-S-S-S-S-L)在培训前阶段将一个有效的成本基础和成本基础上运行。我们所观察的常规-LLLLV-L-L-L-L)在前战略上,我们所观察-S-S-S-S-L-S-S-S-S-S-S-S-S-L-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-I-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** DeepSeek-VL 关注真实世界场景下的图文理解，混合视觉编码器、OCR 和网页数据配方都值得看。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 一个视觉编码器很难同时兼顾全局语义和局部文字/细节。混合编码器让两个分支看同一张图的不同分辨率，再把特征拼起来分类。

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
| instruction tuning | 指令微调 | 使用指令—响应对训练模型遵循任务描述。 |
| fine-tuning | 微调 | 在预训练模型上针对下游任务继续训练。 |
| pretraining | 预训练 | 在大规模数据上用通用目标先训练基础模型。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  ├─→ 下采样到 16x16 → semantic ConvBranch → (B,64)
  └─→ 原始 32x32    → detail ConvBranch    → (B,64)

hybrid: concat → (B,128) → Linear(128,64) → GELU → Linear(64,10)
semantic/detail 模式：只使用其中一个分支
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final mode=semantic test_loss=1.6366 test_acc=0.4082 elapsed=15.98s
final mode=detail test_loss=1.6526 test_acc=0.3691 elapsed=0.66s
final mode=hybrid test_loss=1.5465 test_acc=0.4453 elapsed=0.85s
```

**中文结果解读：**

- 在 CIFAR 小图实验中，语义分支（40.82%）强于细节分支（36.91%）。
- 混合分支达到 44.53%，说明两种分辨率的特征可以互补。
- 混合模型参数量是单分支的约 2 倍，因此收益也伴随成本上升。
- 本实验不能代表 DeepSeek-VL 在 OCR 和图表任务上的效果；那些任务需要真实高分辨率数据。

**局限与差异 / Limitations & differences：**

- 官方使用 SigLIP + SAM 等强视觉编码器；
- 官方有视觉 token 压缩、动态分辨率和 DeepSeek-VL2 的 MoE 架构；
- 本课用两个小 CNN 分支模拟“语义 + 细节”；
- 没有 OCR、网页、图表等真实世界预训练数据。

本地官方代码：`courses/23-deepseek-vl/code/DeepSeek-VL/` 和 `DeepSeek-VL2/`；项目：<https://github.com/deepseek-ai/DeepSeek-VL>。

## 7. Reading Questions / 读后问题

1. 为什么用 SigLIP + SAM/其他视觉编码器混合？
2. 高分辨率图像如何避免视觉 token 爆炸？
3. 网页截图、OCR、图表数据在预训练中如何构造？
4. DeepSeek-VL2 的 MoE 视觉-语言架构改进了什么？
5. 真实世界数据比学术 benchmark 多覆盖了哪些难点？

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
