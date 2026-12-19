# MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes

> 中英双语精读材料 · 第 22 课 `22-minicpm-v-4.5` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes
- **中文课程:** 第 22 课 · MiniCPM-V 4.5
- **Authors:** Tianyu Yu 等（MiniCPM-V Team / OpenBMB）
- **Venue / 发表:** arXiv preprint / 技术报告（2025）
- **arXiv:** [2509.18154](https://arxiv.org/abs/2509.18154)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Multimodal Large Language Models (MLLMs) are undergoing rapid progress and represent the frontier of AI development. However, their training and inference efficiency have emerged as a core bottleneck in making MLLMs more accessible and scalable. To address the challenges, we present MiniCPM-V 4.5, an 8B parameter model designed for high efficiency and strong performance. We introduce three core improvements in model architecture, data strategy and training method: a unified 3D-Resampler model architecture for highly compact encoding over images and videos, a unified learning paradigm for document knowledge and text recognition without heavy data engineering, and a hybrid reinforcement learning strategy for proficiency in both short and long reasoning modes. Comprehensive experimental results in OpenCompass evaluation show that MiniCPM-V 4.5 surpasses widely used proprietary models such as GPT-4o-latest, and significantly larger open-source models such as Qwen2.5-VL 72B. Notably, the strong performance is achieved with remarkable efficiency. For example, on the widely adopted VideoMME benchmark, MiniCPM-V 4.5 achieves state-of-the-art performance among models under 30B size, using just 46.7\% GPU memory cost and 8.7\% inference time of Qwen2.5-VL 7B.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

多式大语言模型(MLLM)正在迅速取得进展,并代表了AI开发的前沿,然而,其培训和推导效率已成为使MLLM模型更容易接触和可伸缩的核心瓶颈。为了应对挑战,我们提出了MiniCPM-V4.5,这是一个8B参数模型,目的是提高效率和业绩强。我们提出了模型结构、数据战略和培训方法的三个核心改进:一个用于图像和视频高度紧凑编码的统一的3D-复苏模型结构,一个用于不使用重数据工程的文件知识和文本识别的统一学习模式,以及一个用于短长推法模式熟练程度的文件知识和文本识别的混合强化学习战略。开放Compass评价的综合实验结果表明,MiniCPM-V4.5超过了广泛使用的专利模型,如GPT-4o-last,以及显著扩大的开放源模型,如Quen2.5-VL 72B。值得注意的是,业绩显著,取得了显著的效率。例如,广泛采用的视频MME基准、MCPM-V 4.5在30B范围内的模型中取得了最新成绩,仅使用G7-PU Q-V. Q.7.L.

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** MiniCPM-V 4.5 从架构、数据和训练配方三方面优化效率，适合研究“小模型、强 OCR、视频压缩”。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 3D-Resampler 同时压缩空间与时间：视觉 token 带有空间二维位置，也带有帧编号（时间）位置；一组可学习 query 对所有帧的所有 patch 做 cross-attention，得到固定 Q 个 token。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| reinforcement learning | 强化学习 | 通过奖励和策略优化训练模型行为。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
视频 (B,T,3,32,32)
  → 每帧 PatchEmbed(4x4)               (B,T,64,64)
  → 加 2D spatial sincos 位置
  → 加 帧编号 temporal embedding
  → T*64 个时空 token
  → Resampler3D:
      学习到的 Q=16 个 query
      query → 帧 token 的 cross-attention
  → (B,16,64) → mean → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.7779 test_acc=0.3457 elapsed=16.38s
```

**中文结果解读：**

- 模型能把两帧时空 token 压成 16 个 query 并完成分类，说明时空位置和 cross-attention 路径可用。
- 34.57% 不高，因为数据只有 2048 张 CIFAR、两帧只是翻转、没有真实视频时序。
- 真实 MiniCPM-V 4.5 可以在 6 帧 448×448 上做到 64 token 的压缩率；本课为小图小预算的教学版本。

**局限与差异 / Limitations & differences：**

- 官方使用 SigLIP2 视觉编码器、3D-Resampler 和更大的 LLM；
- 官方视频帧数、分辨率和压缩率都大得多；
- 本课用两帧翻转图合成“视频”，用分类头代替生成式回答；
- 没有实现 fast/deep thinking 和 OCR 训练配方。

本地官方代码：`courses/22-minicpm-v-4.5/code/MiniCPM-V/`；项目：<https://github.com/OpenBMB/MiniCPM-V>。

## 7. Reading Questions / 读后问题

1. 3D-Resampler 如何压缩视频 token？压缩率与信息损失如何权衡？
2. 统一 OCR 和知识学习的数据配方是什么？
3. fast/deep thinking 的控制逻辑与推理成本是什么？
4. MiniCPM-V 4.5 相对 2.6 的主要升级在哪里？
5. 效率指标应该怎样报告才有可比性？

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
