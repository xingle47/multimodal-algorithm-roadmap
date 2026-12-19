# Kimi-VL Technical Report

> 中英双语精读材料 · 第 26 课 `26-kimi-vl` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Kimi-VL Technical Report
- **中文课程:** 第 26 课 · Kimi-VL
- **Authors:** Kimi Team（Moonshot AI）
- **Venue / 发表:** arXiv preprint / 技术报告（2025）
- **arXiv:** [2504.07491](https://arxiv.org/abs/2504.07491)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We present Kimi-VL, an efficient open-source Mixture-of-Experts (MoE) vision-language model (VLM) that offers advanced multimodal reasoning, long-context understanding, and strong agent capabilities - all while activating only 2.8B parameters in its language decoder (Kimi-VL-A3B). Kimi-VL demonstrates strong performance across challenging domains: as a general-purpose VLM, Kimi-VL excels in multi-turn agent tasks (e.g., OSWorld), matching flagship models. Furthermore, it exhibits remarkable capabilities across diverse challenging vision language tasks, including college-level image and video comprehension, OCR, mathematical reasoning, and multi-image understanding. In comparative evaluations, it effectively competes with cutting-edge efficient VLMs such as GPT-4o-mini, Qwen2.5-VL-7B, and Gemma-3-12B-IT, while surpassing GPT-4o in several key domains. Kimi-VL also advances in processing long contexts and perceiving clearly. With a 128K extended context window, Kimi-VL can process diverse long inputs, achieving impressive scores of 64.5 on LongVideoBench and 35.1 on MMLongBench-Doc. Its native-resolution vision encoder, MoonViT, further allows it to see and understand ultra-high-resolution visual inputs, achieving 83.2 on InfoVQA and 34.5 on ScreenSpot-Pro, while maintaining lower computational cost for common tasks. Building upon Kimi-VL, we introduce an advanced long-thinking variant: Kimi-VL-Thinking-2506. Developed through long chain-of-thought (CoT) supervised fine-tuning (SFT) and reinforcement learning (RL), the latest model exhibits strong long-horizon reasoning capabilities (64.0 on MMMU, 46.3 on MMMU-Pro, 56.9 on MathVision, 80.1 on MathVista, 65.2 on VideoMMMU) while obtaining robust general abilities. Code and models are publicly accessible at https://github.com/MoonshotAI/Kimi-VL.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们展示了Kimi-VL,这是一个高效的开放源代码Mixture-Flor-Exters (MOLM) 愿景模型(VLM),该模型提供先进的多式推理、长式理解和强大的代理能力,同时仅激活其语言解码器(Kimi-VL-A3B)中的2.8B参数。Kimi-VL显示在具有挑战性的领域有很强的性能:通用VLM、Kimi-VLL在多轮式代理任务(例如,OSWorld)中优于多式视频任务。此外,它展示了各种具有挑战性的愿景语言任务中的非凡能力,包括大学一级图像和视频理解、OCRMR、数学推理和多图像理解。在比较评估中,它与高端VLMLMMM-MMMM(作为通用工具,在多个关键领域中超过GPT-4,在远程解算器上,基米-L-L-LL-T,在长式处理中可以实现长式的长式进展,并清楚地看到。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Kimi-VL 以 MoE、长上下文和 Agent 能力为特色，展示了高效激活参数路线的另一种 VLM 设计。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** Kimi-VL 的 MoonViT 不强行把图像 resize 到固定分辨率，而是用 2D RoPE 给每个 patch 注入行列位置，让 attention 直接感知二维空间；语言侧再配合 MoE 以较少激活参数运行。 那本课为什么不实现 MoE？ 因为 `25 Seed1.5-VL` 已经实现 Native resolution + top-2 Sparse MoE；本课聚焦另一个核心机制：MoonViT 的 2D RoPE。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| mixture of experts (MoE) | 混合专家 | 多个专家子网络配合路由器的稀疏结构。 |
| OCR | 光学字符识别 | 从图像中识别文本字符。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| fine-tuning | 微调 | 在预训练模型上针对下游任务继续训练。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| reinforcement learning | 强化学习 | 通过奖励和策略优化训练模型行为。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
32x32  → PatchEmbed(4x4) → 8x8=64 tokens
24x32  → PatchEmbed(4x4) → 6x8=48 tokens

每个 token 有 (row, col) 坐标
  → 2D RoPE 给 Q/K 加行、列旋转
  → RoPEBlock × 2
  → mean pooling → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final acc32=0.3965 acc24x32=0.4277 elapsed=19.75s
```

**中文结果解读：**

- 同一个模型能处理 64 token 和 48 token 的输入，说明 2D RoPE 不依赖固定位置表。
- 24×32 的准确率略高，可能与 token 数、正则化和随机性有关；不能直接推导出“更少 token 更好”。
- 本课没有实现 Kimi-VL 的 MoE、长上下文和 Agent 评测；MoonViT 的 2D RoPE 与 native resolution 是本课的核心。

**局限与差异 / Limitations & differences：**

- 官方 MoonViT 使用更大模型和更复杂的预训练配方；
- 官方语言侧使用 MoE 和长上下文；
- 本课用小型 Transformer + 分类头；
- 没有真实多图/视频 Agent 任务。

本地官方代码：`courses/26-kimi-vl/code/Kimi-VL/`；项目：<https://github.com/MoonshotAI/Kimi-VL>。

## 7. Reading Questions / 读后问题

1. Kimi-VL 的 MoonViT 如何支持原生分辨率输入？
2. MoE 语言侧激活 2.8B 参数意味着什么？
3. 长上下文多图/视频理解如何实现？
4. Kimi-VL 的 Agent 能力在论文中如何评测？
5. 效率、长上下文和推理能力之间的取舍是什么？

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
