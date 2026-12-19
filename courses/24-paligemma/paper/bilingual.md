# PaliGemma: A versatile 3B VLM for transfer

> 中英双语精读材料 · 第 24 课 `24-paligemma` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** PaliGemma: A versatile 3B VLM for transfer
- **中文课程:** 第 24 课 · PaliGemma
- **Authors:** Lucas Beyer 等（Google DeepMind）
- **Venue / 发表:** arXiv preprint / 技术报告（2024）
- **arXiv:** [2407.07726](https://arxiv.org/abs/2407.07726)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

PaliGemma is an open Vision-Language Model (VLM) that is based on the SigLIP-So400m vision encoder and the Gemma-2B language model. It is trained to be a versatile and broadly knowledgeable base model that is effective to transfer. It achieves strong performance on a wide variety of open-world tasks. We evaluate PaliGemma on almost 40 diverse tasks including standard VLM benchmarks, but also more specialized tasks such as remote-sensing and segmentation.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

PaliGemma是一个开放的视野-语言模型(VLM),以SigLIP-So400m愿景编码器和Gemma-2B语言模型为基础,经过培训成为能够有效转让的多功能和广泛知识的基础模型,在各种开放世界的任务中取得了强有力的业绩,我们评估了包括标准VLM基准在内的近40项不同任务,以及遥感和分区等更为专门的任务。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** PaliGemma 用 SigLIP + Gemma-2B 构成 3B 级 VLM，强调 transfer 和多任务 token 设计，适合学习轻量 VLM 的微调配方。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** Prefix-LM 把“图像 + 提示文本”当作 prefix，prefix 内部可以双向注意；后续回答 token 只能看到 prefix 和自己的历史。本课用 1 个 `[ANSWER]` token 做 10 类分类，验证这条掩码数据流。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| segmentation | 图像分割 | 为图像区域或像素生成掩码。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
[图像 token ×64] [prompt 字符 token ×L] [ANSWER]
|<---------- prefix ---------->|   |answer|
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.8301 test_acc=0.3496 elapsed=16.95s
```

**中文结果解读：**

- prefix-LM 掩码路径能正常训练和反向传播。
- 分类准确率 34.96%，与之前的小 VLM 实验处于同一量级；该实验的目标不是刷分类精度。
- PaliGemma 的强能力来自 3B 参数、SigLIP 预训练视觉编码器、Gemma LLM 和大规模多任务数据；本课只验证 prefix-LM 注意力结构。

**局限与差异 / Limitations & differences：**

- 官方使用 SigLIP + Gemma-2B；
- 官方有 location token（4 个坐标 token）、segmentation token 和检测/分割微调；
- 本课只实现 prefix-LM 掩码、图像 token、字符 prompt 和 ANSWER 分类 token；
- 没有真实文本生成、检测框/掩码监督和大规模训练。

本地代码：`courses/24-paligemma/code/transformers-paligemma/` 和 `pytorch-paligemma/`；官方项目：<https://github.com/google-research/big_vision>。

## 7. Reading Questions / 读后问题

1. SigLIP 相比 CLIP 的视觉-语言预训练目标有什么不同？
2. PaliGemma 的 3B 参数由哪些模块组成？
3. location/segmentation 专用 token 如何表示检测框和掩码？
4. 为什么特别强调 transfer 和 fine-tuning recipe？
5. PaliGemma 与 LLaVA-1.5 的结构、训练数据和部署成本有什么差别？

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
