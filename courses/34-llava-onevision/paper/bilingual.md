# LLaVA-OneVision: Easy Visual Task Transfer

> 中英双语精读材料 · 第 34 课 `34-llava-onevision` · P2 · 设计与训练配方

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** LLaVA-OneVision: Easy Visual Task Transfer
- **中文课程:** 第 34 课 · LLaVA-OneVision
- **Authors:** Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Yanwei Li, Ziwei Liu, Chunyuan Li
- **Venue / 发表:** arXiv 2024 / 技术报告（2024）
- **arXiv:** [2408.03326](https://arxiv.org/abs/2408.03326)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We present LLaVA-OneVision, a family of open large multimodal models (LMMs) developed by consolidating our insights into data, models, and visual representations in the LLaVA-NeXT blog series. Our experimental results demonstrate that LLaVA-OneVision is the first single model that can simultaneously push the performance boundaries of open LMMs in three important computer vision scenarios: single-image, multi-image, and video scenarios. Importantly, the design of LLaVA-OneVision allows strong transfer learning across different modalities/scenarios, yielding new emerging capabilities. In particular, strong video understanding and cross-scenario capabilities are demonstrated through task transfer from images to videos.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们展示了LLAVA-One Vision(LARVA-One Vision),这是一个通过整合我们对LLAVA-NeXT博客系列中的数据、模型和视觉表现的洞察力而开发的开放型大型多式联运模型(LMMs)组成的大家庭。我们的实验结果表明,LLAVA-OneVA-One Vision(LOVA-One Vision)是第一个能够同时在三种重要的计算机愿景情景中推展开放式LMMs性能界限的单一模型:单一图像、多图像和视频情景。重要的是,LLAVA-One Vision(One Vision)的设计允许在不同模式/假设中进行强有力的转移学习,从而产生新的能力。特别是通过将任务从图像转移到视频,展示了强大的视频理解和跨场演能力。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** LLaVA-OneVision 用一个模型统一单图、多图和视频任务，重点看 AnyRes 输入、视觉 token 组织和跨任务迁移。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** AnyRes 不是把整张图直接压成一个向量，而是把高分辨率图像切成网格子图，同时保留一张全局缩略图；每个子图与缩略图分别编码，最后拼接成一条视觉 token 序列。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → AnyResTiler
       choose_grid(height,width)
       split into rows × cols tiles
       + global thumbnail
  → crops (B, num_tiles+1, 3, h, w)
  → PatchEmbed (共享)
  → projector
  → [CLS] + visual tokens
  → Transformer × 2
  → [CLS] head
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.7181 test_acc=0.3496 elapsed=12.50s
```

**中文结果解读：**

详细结果解读见 `../impl/README.md` 和 `../impl/results.md`。

**局限与差异 / Limitations & differences：**

- 官方使用大量高分辨率图像、视觉 encoder 固定分辨率、LLM 和生成式训练；
- 本课用 CIFAR-10 小图和两层小 Transformer 验证 AnyRes 数据流；
- 没有实现多图/视频任务迁移和 0.5B/7B 权重推理；
- 没有实现 T5/Qwen 语言模型。

本地官方代码：`courses/34-llava-onevision/code/LLaVA-NeXT/`；项目：<https://github.com/LLaVA-VL/LLaVA-NeXT>。

## 7. Reading Questions / 读后问题

1. AnyRes 如何把不同长宽比的图像切成多个子图？
2. 子图 token 与全局缩略图 token 如何拼接？
3. 同一个模型如何服务单图、多图和视频？
4. 视觉 token 预算在任务之间如何分配？
5. OneVision 的迁移实验说明了什么？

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
