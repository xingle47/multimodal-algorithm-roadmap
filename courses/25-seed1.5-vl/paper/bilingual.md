# Seed1.5-VL Technical Report

> 中英双语精读材料 · 第 25 课 `25-seed1.5-vl` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Seed1.5-VL Technical Report
- **中文课程:** 第 25 课 · Seed1.5-VL
- **Authors:** Dong Guo, Faming Wu, Feida Zhu 等（ByteDance Seed）
- **Venue / 发表:** arXiv preprint / 技术报告（2025）
- **arXiv:** [2505.07062](https://arxiv.org/abs/2505.07062)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We present Seed1.5-VL, a vision-language foundation model designed to advance general-purpose multimodal understanding and reasoning. Seed1.5-VL is composed with a 532M-parameter vision encoder and a Mixture-of-Experts (MoE) LLM of 20B active parameters. Despite its relatively compact architecture, it delivers strong performance across a wide spectrum of public VLM benchmarks and internal evaluation suites, achieving the state-of-the-art performance on 38 out of 60 public benchmarks. Moreover, in agent-centric tasks such as GUI control and gameplay, Seed1.5-VL outperforms leading multimodal systems, including OpenAI CUA and Claude 3.7. Beyond visual and video understanding, it also demonstrates strong reasoning abilities, making it particularly effective for multimodal reasoning challenges such as visual puzzles. We believe these capabilities will empower broader applications across diverse tasks. In this report, we mainly provide a comprehensive review of our experiences in building Seed1.5-VL across model design, data construction, and training at various stages, hoping that this report can inspire further research. Seed1.5-VL is now accessible at https://www.volcengine.com/ (Volcano Engine Model ID: doubao-1-5-thinking-vision-pro-250428)

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们提出Seed1.5-VL,这是一个旨在推进通用多式联运理解和推理的视觉基础模型;Sed1.5-VL,由532M参数视觉编码器和20B有效参数的混合专家(MOE)LLM(MO)LLM组成,尽管其结构相对紧凑,但它在广泛的公共VLM基准和内部评价套件中表现良好,在60个公共基准中的38个达到最新业绩;此外,在GUI控制和游戏等代理中心任务中,Sed1.5-VL超越主要多式联运系统,包括OpenAI CUA和Claude 3.7。除了视觉和视频理解外,它还展示了很强的推理能力,使其对视觉拼图等多式推理挑战特别有效。我们认为,这些能力将赋予各种任务更广泛的应用能力。在本报告中,我们主要全面审查我们在各种模型设计、数据构建和培训中建立Sed1.5-VL的经验,希望本报告能够激发进一步研究。Sead1.5-VpRO-25L现在可以在 http://www.dologs.

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Seed1.5-VL 展示原生分辨率 SeedViT、MoE 语言模型和超大规模多模态预训练的组合，覆盖图像、视频、GUI 和游戏。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 原生分辨率意味着不把图片强行缩放到固定方形；不同长宽比产生不同数量的 patch token，模型仍能处理。MoE 则把 FFN 拆成多个专家，每个 token 只走其中 top-k 个，从而在不增加激活计算的情况下扩大总参数量。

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
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
32x32   → PatchEmbed(4x4) → 8x8=64 tokens
24x32   → PatchEmbed(4x4) → 6x8=48 tokens

两者共用：
  加 2D sincos 位置编码
  → TransformerEncoderLayer × 2
  → SparseMoE(top_k=2, experts=4)
  → mean pooling → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final acc32=0.3770 acc24x32=0.3906 elapsed=23.78s
```

**中文结果解读：**

- 同一个参数集可以处理 64 个和 48 个 token 的输入。
- 24×32 的准确率略高，但这可能来自 token 数、正则化和小数据集噪声，不应过度解释。
- 137k 参数、4 个专家只是 MoE 的 toy 版本；Seed1.5-VL 使用更大总参数和只激活约 20B 的 MoE。

**局限与差异 / Limitations & differences：**

- 官方 SeedViT 支持真正任意长宽比和更高分辨率；
- 官方语言侧使用大规模 MoE，并有 3T tokens 预训练数据；
- 本课只实现 MoE 的 top-k 路由和原生分辨率 patch token 接口；
- 没有实现图像、视频、GUI、游戏统一序列建模和大规模训练。

本地官方代码：`courses/25-seed1.5-vl/code/Seed1.5-VL/`；项目页面：<https://seed.bytedance.com/tech/seed1_5_vl>。

## 7. Reading Questions / 读后问题

1. SeedViT 如何处理任意长宽比的原生分辨率？
2. 为什么语言侧采用 MoE，只激活 20B 参数？
3. 3T tokens 的多模态预训练数据如何配比？
4. 图像、视频、GUI、游戏任务如何统一成序列建模？
5. 模型能力与推理成本之间如何权衡？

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
