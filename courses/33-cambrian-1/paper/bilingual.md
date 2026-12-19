# Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs

> 中英双语精读材料 · 第 33 课 `33-cambrian-1` · P2 · 设计与训练配方

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs
- **中文课程:** 第 33 课 · Cambrian-1
- **Authors:** Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Austin Wang, Rob Fergus, Yann LeCun, Saining Xie
- **Venue / 发表:** NeurIPS 2024（2024）
- **arXiv:** [2406.16860](https://arxiv.org/abs/2406.16860)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We introduce Cambrian-1, a family of multimodal LLMs (MLLMs) designed with a vision-centric approach. While stronger language models can enhance multimodal capabilities, the design choices for vision components are often insufficiently explored and disconnected from visual representation learning research. This gap hinders accurate sensory grounding in real-world scenarios. Our study uses LLMs and visual instruction tuning as an interface to evaluate various visual representations, offering new insights into different models and architectures -- self-supervised, strongly supervised, or combinations thereof -- based on experiments with over 20 vision encoders. We critically examine existing MLLM benchmarks, address the difficulties involved in consolidating and interpreting results from various tasks, and introduce a new vision-centric benchmark, CV-Bench. To further improve visual grounding, we propose the Spatial Vision Aggregator (SVA), a dynamic and spatially-aware connector that integrates high-resolution vision features with LLMs while reducing the number of tokens. Additionally, we discuss the curation of high-quality visual instruction-tuning data from publicly available sources, emphasizing the importance of data source balancing and distribution ratio. Collectively, Cambrian-1 not only achieves state-of-the-art performance but also serves as a comprehensive, open cookbook for instruction-tuned MLLMs. We provide model weights, code, supporting tools, datasets, and detailed instruction-tuning and evaluation recipes. We hope our release will inspire and accelerate advancements in multimodal systems and visual representation learning.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们引入了Cambrian-1,这是一套以视觉为中心的多式LMM(MLLM),这是一套以视觉为中心的多式LM(MLLM)方法设计的多式LM(MLLM),虽然较强的语言模型可以提高多式联运能力,但愿景组成部分的设计选择往往没有得到充分的探索,而且与视觉代表学习研究脱节。这一差距妨碍了在现实世界情景中准确的感官地面定位。我们的研究利用LLMM和视觉指导调整作为接口,以评价各种视觉表现,提供对不同模型和结构的新见解 -- -- 自我监督、严密监督或组合 -- -- 的实验。我们严格地审查现有的MLLM基准,解决整合和解释各种任务成果方面的困难,并引入新的以视觉为中心的基准CV-Bench。为了进一步改善视觉地面定位,我们建议空间视野聚合器(SVAVA)是一个动态和空间认知的连接器,将高分辨率的视觉特征与LMS(LM)结合,同时减少象征性的数量。我们讨论从公共来源获得的高质量多媒体指导数据转换数据数据,强调数据源平衡和分布分析比重的重要性。我们集体、Cambrian-LLLLLLD(我们不仅提供业绩学习工具,也提供开放性学习工具,而且不提供开放性的数据,也提供开放性学习工具,也提供开放性的数据-学习工具。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Cambrian-1 从“视觉中心”出发，系统比较 20 多种视觉编码器、连接器和训练数据，并开源模型、代码、数据和评测套件，是一篇方法 + 资源都很完整的论文。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 不同视觉 backbone/分辨率提供互补信息。SVA 先把多尺度特征加上空间位置和层级 embedding，再用 learnable query 对融合后的 80 个 token 做 spatial cross-attention，输出固定 8 个视觉 token。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| visual grounding | 视觉定位 | 将文本短语对应到图像中的区域或对象。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| instruction tuning | 指令微调 | 使用指令—响应对训练模型遵循任务描述。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| multimodal large language model (MLLM) | 多模态大语言模型 | 以 LLM 为骨干并接入视觉等模态的模型。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  ├─→ PatchEncoder(patch=4) → 8x8=64 tokens → + 2D pos + level 0
  └─→ PatchEncoder(patch=8) → 4x4=16 tokens → + 2D pos + level 1
拼接 → 80 tokens
8 个可学习 query → cross-attention → 8 个视觉摘要
→ mean → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.7086 test_acc=0.3887 elapsed=13.29s
```

**中文结果解读：**

- 38.87% 高于随机 10%，说明多尺度 token 经 SVA 能够完成分类。
- 输出 token 只有 8 个，验证了“多尺度输入 → 固定 query 数”的接口。
- 没有实现 Cambrian-1 的多个真实视觉 encoder、CV-Bench 和完整多模态数据；本课的目标是 SVA 数据流。

**局限与差异 / Limitations & differences：**

- 官方有多视觉 backbone、更大分辨率、更多 query、真实大规模训练；
- 本课用两条小 patch encoder 模拟多尺度；
- SVA 简化为一层 cross-attention，没有完整的 deformable attention；
- 用分类代替生成式 MLLM。

本地官方代码：`courses/33-cambrian-1/code/cambrian/`；项目：<https://github.com/cambrian-mllm/cambrian>。

## 7. Reading Questions / 读后问题

1. 为什么说视觉表征是当前 MLLM 的瓶颈？
2. Spatial Vision Aggregator（SVA）如何融合多个视觉 backbone？
3. 不同视觉编码器的监督信号和分辨率如何影响 VLM？
4. 如何用 CV-Bench 这类视觉中心 benchmark 做评测？
5. Cambrian-1 的开放数据/代码策略为什么重要？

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
