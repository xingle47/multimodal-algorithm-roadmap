# InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning

> 中英双语精读材料 · 第 30 课 `30-instructblip` · P2 · 架构与对齐

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning
- **中文课程:** 第 30 课 · InstructBLIP
- **Authors:** Wenliang Dai, Junnan Li, Dongxu Li, Anthony Meng Huat Tiong, Junqi Zhao, Weisheng Wang, Boyang Li, Pascale Fung, Steven Hoi
- **Venue / 发表:** NeurIPS 2023（2023）
- **arXiv:** [2305.06500](https://arxiv.org/abs/2305.06500)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Large-scale pre-training and instruction tuning have been successful at creating general-purpose language models with broad competence. However, building general-purpose vision-language models is challenging due to the rich input distributions and task diversity resulting from the additional visual input. Although vision-language pretraining has been widely studied, vision-language instruction tuning remains under-explored. In this paper, we conduct a systematic and comprehensive study on vision-language instruction tuning based on the pretrained BLIP-2 models. We gather 26 publicly available datasets, covering a wide variety of tasks and capabilities, and transform them into instruction tuning format. Additionally, we introduce an instruction-aware Query Transformer, which extracts informative features tailored to the given instruction. Trained on 13 held-in datasets, InstructBLIP attains state-of-the-art zero-shot performance across all 13 held-out datasets, substantially outperforming BLIP-2 and larger Flamingo models. Our models also lead to state-of-the-art performance when finetuned on individual downstream tasks (e.g., 90.7% accuracy on ScienceQA questions with image contexts). Furthermore, we qualitatively demonstrate the advantages of InstructBLIP over concurrent multimodal models. All InstructBLIP models are open-sourced at https://github.com/salesforce/LAVIS/tree/main/projects/instructblip.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

大规模培训前和教学调整成功地创建了具有广泛能力的通用语言模式,然而,由于额外视觉投入的丰富投入分布和任务多样性,建立通用愿景语言模式具有挑战性。虽然对愿景语言预培训进行了广泛研究,但愿景语言教学调整仍未得到充分探讨。在本文件中,我们根据经过预先培训的BLIP-2模型,对愿景语言教学调整进行了系统和全面的研究。我们收集了26套公开的数据集,涵盖各种各样的任务和能力,并将其转换为规范调制格式。此外,我们引入了一种具有教识的Query 变换器,根据给定的指令生成了信息性特征。在13个留置数据集上进行了培训,“BLIP指令”在所有13个留置数据集中实现了最新的零发性表现,大大超过BLIP-2和更大的Flamingo模型。我们的模型在对单个下游任务进行微调时,也导致最先进的业绩(e.g.reawe,90.7%的智能Querryal-IPA/SIRA/SIRA/SIRQA/SIRA/SIRBRIB/SIRA/SIRA/SIRA/SIRB/SIRBRBRBRBRB/RBRBRBRBRRRRMRBRRRRRRRMRRRRMRRRMRRRR) 上的所有背景。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** InstructBLIP 把 BLIP-2 的 Q-Former 改成 instruction-aware：文本指令不仅进入 LLM，也参与 Q-Former 的 query 生成，是视觉指令微调从“能对话”走向“能遵循任务”的关键一步。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** BLIP-2 的 Q-Former 只从图像抽取信息。InstructBLIP 让指令也进入 Q-Former：query 同时 attend 图像和指令，所以同一条图像面对不同任务会产生不同的视觉 query。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| instruction tuning | 指令微调 | 使用指令—响应对训练模型遵循任务描述。 |
| pretraining | 预训练 | 在大规模数据上用通用目标先训练基础模型。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 → PatchEmbed(4x4) → 64 个图像 token
指令 → 字符 embedding → 指令 token
可学习 query (8 个)
   → query 自注意力
   → query 看图像 token
   → query 看指令 token（屏蔽 padding）
   → FFN
   → 8 个 instruction-aware query
     → mean → 10 类 head / 2 类 head
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final acc10=0.3633 acc_binary=0.8320 query_diff=0.037232 elapsed=20.32s
```

**中文结果解读：**

- `query_diff > 0` 说明指令确实改变了 Q-Former 输出的 query，不只是改变了最后分类头。
- 同一图像在两条指令下产生不同 query，符合 InstructBLIP 的 instruction-aware 设计。
- 二分类准确率 83.2% 高于 10 类；二分类本身更简单，且动物类占多数。
- 10 类准确率 36.3% 受限于小数据、小模型、字符级指令和从零训练。

**局限与差异 / Limitations & differences：**

- 官方使用 LAVIS、BLIP-2 初始化的 Q-Former、T5/Vicuna 和大规模指令数据；
- 本课用字符级指令 embedding、小型 Q-Former 和两个分类头代替生成式 LLM；
- 没有实现完整的 InstructBLIP 多任务指令调优和 LAVIS 配置系统；
- 但保留了“指令 token 参与 Q-Former”的最关键结构。

本地官方代码：`courses/30-instructblip/code/LAVIS/`；项目：<https://github.com/salesforce/LAVIS/tree/main/projects/instructblip>。

## 7. Reading Questions / 读后问题

1. InstructBLIP 的 instruction-aware Q-Former 与 BLIP-2 的 Q-Former 差在哪里？
2. 指令文本如何影响视觉 query 的产生？
3. 为什么说 instruction tuning 改变了模型对任务描述的依赖？
4. Q-Former 的 query 数与视觉 token 数如何权衡？
5. InstructBLIP 的训练数据和评测方式有什么特点？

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
