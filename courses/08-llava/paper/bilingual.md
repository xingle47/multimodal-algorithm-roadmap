# Visual Instruction Tuning

> 中英双语精读材料 · 第 8 课 `08-llava` · P1 · VLM 入门

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Visual Instruction Tuning
- **中文课程:** 第 8 课 · LLaVA
- **Authors:** Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee
- **Venue / 发表:** NeurIPS 2023 (Oral)（2023）
- **arXiv:** [2304.08485](https://arxiv.org/abs/2304.08485)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Instruction tuning large language models (LLMs) using machine-generated instruction-following data has improved zero-shot capabilities on new tasks, but the idea is less explored in the multimodal field. In this paper, we present the first attempt to use language-only GPT-4 to generate multimodal language-image instruction-following data. By instruction tuning on such generated data, we introduce LLaVA: Large Language and Vision Assistant, an end-to-end trained large multimodal model that connects a vision encoder and LLM for general-purpose visual and language understanding.Our early experiments show that LLaVA demonstrates impressive multimodel chat abilities, sometimes exhibiting the behaviors of multimodal GPT-4 on unseen images/instructions, and yields a 85.1% relative score compared with GPT-4 on a synthetic multimodal instruction-following dataset. When fine-tuned on Science QA, the synergy of LLaVA and GPT-4 achieves a new state-of-the-art accuracy of 92.53%. We make GPT-4 generated visual instruction tuning data, our model and code base publicly available.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

使用机器生成的辅助教学数据调整大型语言模型(LLMS)的教学,提高了新任务零发能力,但在多式联运领域,这一想法的探索较少。在本文件中,我们首次尝试使用只使用语言的GPT-4来生成多式语言图像教学跟踪数据。通过对此类生成数据进行指令调整,我们引入了LLOVA:大语言和愿景助理,这是一种经过端对端培训的大型多式联运模型,将视觉编码编码器和LLMM连接起来,用于一般目的视觉和语言理解。我们的早期实验显示,LLAVA展示了令人印象深刻的多模范聊天能力,有时在看不见的图像/指令上展示了GPT-4多式联运的动作,与GPT-4相比,在合成多式教学数据集上取得了85.1%的相对分。当对科学QA进行微调时,LLAVA和GPT-4的协同作用达到了92.53%的新的最新精确度。我们把GPT-4生成的视觉指示数据、我们的模型和代码基础公开提供。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** LLaVA 用 GPT-4 生成多模态指令数据，并用简单的线性投影把视觉编码器接到 LLM。它是理解开源 VLM 训练范式的起点。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** LLaVA 把图像编码器输出经过一个线性层，映射成 LLM 的隐藏维度，再把视觉 token 当作前缀送入 LLM，由 LLM 生成回答。 本课为了在 CIFAR 上快速验证，把 LLM 换成 10 个可学习的输出 token embedding： ```text 图像 → ImageEncoder → LinearProjector → 视觉 token → 与 10 个 output embeddings 做点积 → logits ``` 这保留了“视觉 → projector → 语言空间”的核心接口，但没有实现完整的 LLM。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| instruction tuning | 指令微调 | 使用指令—响应对训练模型遵循任务描述。 |
| fine-tuning | 微调 | 在预训练模型上针对下游任务继续训练。 |
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 → ImageEncoder → LinearProjector → 视觉 token
     → 与 10 个 output embeddings 做点积 → logits
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=2.2189 test_acc=0.4414 elapsed=16.64s
```

**中文结果解读：**

- projector 的接口能跑通，图像特征和输出 token 空间可以联合训练。
- 2048 张图 + 102k 参数 + 15 epoch 导致训练集记忆（train loss 0.525，test loss 2.219）。
- 最终准确率 44.14%，高于 10 类随机，但距离可用 VLM 还很远。
- 真实 LLaVA 使用大规模图文指令数据、CLIP 预训练视觉编码器和大语言模型；本实验只验证 projector 这一层。

**局限与差异 / Limitations & differences：**

本仓库是教学最小实现，规模与完整论文不同。

## 7. Reading Questions / 读后问题

1. LLaVA 的两阶段训练分别训练哪些参数、用什么数据？
2. 为什么简单的线性投影也能取得不错效果？
3. GPT-4 生成的多模态指令数据包含哪几类任务？
4. 视觉 token 是如何与文本 token 拼接的？
5. LLaVA 常见幻觉来自哪里？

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
