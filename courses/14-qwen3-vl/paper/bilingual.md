# Qwen3-VL Technical Report

> 中英双语精读材料 · 第 14 课 `14-qwen3-vl` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Qwen3-VL Technical Report
- **中文课程:** 第 14 课 · Qwen3-VL
- **Authors:** Qwen Team
- **Venue / 发表:** arXiv preprint / 技术报告（2025）
- **arXiv:** [2511.21631](https://arxiv.org/abs/2511.21631)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We introduce Qwen3-VL, the most capable vision-language model in the Qwen series to date, achieving superior performance across a broad range of multimodal benchmarks. It natively supports interleaved contexts of up to 256K tokens, seamlessly integrating text, images, and video. The model family includes both dense (2B/4B/8B/32B) and mixture-of-experts (30B-A3B/235B-A22B) variants to accommodate diverse latency-quality trade-offs. Qwen3-VL delivers three core pillars: (i) markedly stronger pure-text understanding, surpassing comparable text-only backbones in several cases; (ii) robust long-context comprehension with a native 256K-token window for both text and interleaved multimodal inputs, enabling faithful retention, retrieval, and cross-referencing across long documents and videos; and (iii) advanced multimodal reasoning across single-image, multi-image, and video tasks, demonstrating leading performance on comprehensive evaluations such as MMMU and visual-math benchmarks (e.g., MathVista and MathVision). Architecturally, we introduce three key upgrades: (i) an enhanced interleaved-MRoPE for stronger spatial-temporal modeling across images and video; (ii) DeepStack integration, which effectively leverages multi-level ViT features to tighten vision-language alignment; and (iii) text-based time alignment for video, evolving from T-RoPE to explicit textual timestamp alignment for more precise temporal grounding. Under comparable token budgets and latency constraints, Qwen3-VL achieves superior performance in both dense and Mixture-of-Experts (MoE) architectures. We envision Qwen3-VL serving as a foundational engine for image-grounded reasoning, agentic decision-making, and multimodal code intelligence in real-world workflows.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们引入了Quen3-VL,这是迄今在Quwen系列中最有能力的视觉语言模型,在多种多式联运基准中实现优异性能,在多种模式基准中实现优异性能。它原生地支持高达256K象征性、无缝整合文本、图像和视频的断裂环境。模型系列包括密度(2B/4B/8B/3B/3B/32B)和混合专家(30B-A3B/235B-A22B)的变异性,以适应不同水平质量的交错。 Quen3-VL提供三种核心支柱:(一) 明显加强纯文本理解,在几种情况下超过可比较的文本基底线性; (二) 与本地256K-调的窗口进行强性长性文字理解,使文本和内断流模式能够忠实地保存、检索和交叉参照长文件和视频; (三) 单级、多级模型和视频任务之间的高级多式推理推理,表明全面评价的业绩,例如MMMMU和视觉基准(e-V-al-al-al-lix-al-al-lational-lational-lation-Imax、Oxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx、Bxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx、

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Qwen3-VL 是 Qwen 系列当时最新的多模态模型家族，重点看 interleaved-MRoPE、DeepStack、长上下文和推理模式。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 普通 ViT 只把最后一层特征交给连接器。Qwen3-VL 的 DeepStack 把视觉编码器多个深度的特征直接接入语言模型的不同层。本课把它简化为：收集 2 层 ViT 的输出，各自投影后融合，再用融合结果分类。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| TMRoPE / M-RoPE | 多模态旋转位置编码 | 在时间、高度、宽度等维度上扩展的旋转位置编码。 |
| mixture of experts (MoE) | 混合专家 | 多个专家子网络配合路由器的稀疏结构。 |
| visual grounding | 视觉定位 | 将文本短语对应到图像中的区域或对象。 |
| vision transformer (ViT) | 视觉 Transformer | 把图像切成 patch 后作为序列建模的视觉骨干。 |
| retrieval | 检索 | 从候选库中找出与查询最相关的文档或图像。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| alignment | 对齐 | 让不同模态或模型的表示与行为保持一致。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)                  (B,64,64)
  → pos_embed
  → ViT Layer 1 → feature_1          (B,64,64)
  → ViT Layer 2 → feature_2          (B,64,64)
  → DeepStackFusion:
      proj_1(feature_1) + level_1
      proj_2(feature_2) + level_2
      → LayerNorm                     (B,64,64)
  → mean pooling                     (B,64)
  → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.7120 test_acc=0.4258 elapsed=17.81s
```

**中文结果解读：**

- 42.58% 高于随机 10%，说明多层特征融合路径可用。
- 训练 loss 1.1741，测试 loss 1.7120，仍有过拟合。
- 本实验没有实现 interleaved-MRoPE、LLM 注入、256K 上下文和 thinking 模式；它只验证了 DeepStack 的“多层视觉特征进入后续模块”这一核心思想。

**局限与差异 / Limitations & differences：**

- 官方 DeepStack 向 LLM 的多个层注入视觉特征；本课在分类前融合；
- 官方使用更大的视觉编码器、LLM 和长上下文；
- 本课用 2 层、64 维的小模型和 CIFAR 分类任务，速度优先。

本地官方代码：`courses/14-qwen3-vl/code/Qwen3-VL/`；项目：<https://github.com/QwenLM/Qwen3-VL>。

## 7. Reading Questions / 读后问题

1. interleaved-MRoPE 如何同时建模空间和时间位置？
2. DeepStack 为什么要融合 ViT 的多层特征？
3. 256K 上下文窗口对图像/视频/文档有什么意义？
4. instruct 和 thinking 模式分别适合什么任务？
5. dense 和 MoE 版本如何选择？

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
