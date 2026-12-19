# Qwen2.5-VL Technical Report

> 中英双语精读材料 · 第 13 课 `13-qwen2.5-vl` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Qwen2.5-VL Technical Report
- **中文课程:** 第 13 课 · Qwen2.5-VL
- **Authors:** Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge 等（Qwen Team）
- **Venue / 发表:** arXiv preprint / 技术报告（2025）
- **arXiv:** [2502.13923](https://arxiv.org/abs/2502.13923)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We introduce Qwen2.5-VL, the latest flagship model of Qwen vision-language series, which demonstrates significant advancements in both foundational capabilities and innovative functionalities. Qwen2.5-VL achieves a major leap forward in understanding and interacting with the world through enhanced visual recognition, precise object localization, robust document parsing, and long-video comprehension. A standout feature of Qwen2.5-VL is its ability to localize objects using bounding boxes or points accurately. It provides robust structured data extraction from invoices, forms, and tables, as well as detailed analysis of charts, diagrams, and layouts. To handle complex inputs, Qwen2.5-VL introduces dynamic resolution processing and absolute time encoding, enabling it to process images of varying sizes and videos of extended durations (up to hours) with second-level event localization. This allows the model to natively perceive spatial scales and temporal dynamics without relying on traditional normalization techniques. By training a native dynamic-resolution Vision Transformer (ViT) from scratch and incorporating Window Attention, we reduce computational overhead while maintaining native resolution. As a result, Qwen2.5-VL excels not only in static image and document understanding but also as an interactive visual agent capable of reasoning, tool usage, and task execution in real-world scenarios such as operating computers and mobile devices. Qwen2.5-VL is available in three sizes, addressing diverse use cases from edge AI to high-performance computing. The flagship Qwen2.5-VL-72B model matches state-of-the-art models like GPT-4o and Claude 3.5 Sonnet, particularly excelling in document and diagram understanding. Additionally, Qwen2.5-VL maintains robust linguistic performance, preserving the core language competencies of the Qwen2.5 LLM.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们引入了Quwen2.5-VL, 这是最新的Quwen 高级语言视觉语言系列旗舰模型, 展示了基础能力和创新性功能方面的显著进步。 Quwen2.5-VL通过提高视觉识别、 精确对象定位、 强力文档分析以及远程视频理解,在理解和与世界互动方面迈出了一大步。 Quwen2.5-VL的一个突出特征是它能够使用约束框或点精确地将目标本地化。 它提供了来自发票、 表格和表格的强有力的结构化数据提取,以及图表、图表和布局的详细分析。 为了处理复杂的投入, Quwen2.5-VL引入动态解析处理和绝对时间编码,使其能够处理不同大小的图像和视频(最多达几个小时),同时处理延长时间的图像和图像。 Querwen-L-Lwerver-Lworldal-Oral-Silder-IL

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Qwen2.5-VL 是 2025 年开源 VLM 的重要基线，文档解析、视觉定位、视频理解和 GUI Agent 都有覆盖。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 高分辨率图像会产生大量视觉 token。全图注意力的复杂度是 `O(N²)`，Qwen2.5-VL 用窗口注意力把复杂度降为约 `O(N·w²)`，并通过全局层保持整图理解。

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
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)            (B,64,64)   # 8x8 网格
  → 可学习位置编码
  → WindowBlock × 2
      4x4 窗口切分 → 窗口内自注意力 → 还原
  → GlobalBlock
      全部 64 个 token 做一次全局注意力
  → mean pooling                (B,64)
  → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.8447 test_acc=0.4199 elapsed=17.80s
```

**中文结果解读：**

- 41.99% 高于随机 10%，说明窗口注意力 + 最后全局层能完成分类。
- 该结果高于 12 课 M-RoPE 的 34.18%，说明在本小图上窗口切分配合全局层提供了更合适的归纳偏置。
- 这不是 Qwen2.5-VL 的真实规模；真实模型使用 ViT、native dynamic resolution、动态 FPS 采样、M-RoPE 和大规模 LLM。

**局限与差异 / Limitations & differences：**

- 官方视觉编码器使用更深的 ViT、更高分辨率、窗口注意力和全局注意力的特定组合；
- 本课使用 8×8 小网格、2 个窗口层、1 个全局层；
- 没有实现 M-RoPE、native resolution、视频动态 FPS 等完整机制；
- 用分类头代替 LLM。

本地官方代码：`courses/13-qwen2.5-vl/code/Qwen2.5-VL/`；项目：<https://github.com/QwenLM/Qwen2.5-VL>。

## 7. Reading Questions / 读后问题

1. ViT 中的 window attention 如何降低高分辨率图像的注意力开销？
2. 动态 FPS 和绝对时间 token 是怎样处理视频的？
3. 文档解析、定位、GUI Agent 分别用什么输入/输出格式？
4. 为什么 Qwen2.5-VL 适合做长视频理解？
5. Qwen2.5-VL 到 Qwen3-VL 的架构升级是什么？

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
