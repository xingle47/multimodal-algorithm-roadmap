# Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks

> 中英双语精读材料 · 第 36 课 `36-florence-2` · P2 · 统一与全模态

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks
- **中文课程:** 第 36 课 · Florence-2
- **Authors:** Bin Xiao, Haiping Wu, Weijian Xu, Xiyang Dai, Houdong Hu, Yumao Lu, Michael Zeng, Ce Liu, Lu Yuan
- **Venue / 发表:** CVPR 2024（2024）
- **arXiv:** [2311.06242](https://arxiv.org/abs/2311.06242)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We introduce Florence-2, a novel vision foundation model with a unified, prompt-based representation for a variety of computer vision and vision-language tasks. While existing large vision models excel in transfer learning, they struggle to perform a diversity of tasks with simple instructions, a capability that implies handling the complexity of various spatial hierarchy and semantic granularity. Florence-2 was designed to take text-prompt as task instructions and generate desirable results in text forms, whether it be captioning, object detection, grounding or segmentation. This multi-task learning setup demands large-scale, high-quality annotated data. To this end, we co-developed FLD-5B that consists of 5.4 billion comprehensive visual annotations on 126 million images, using an iterative strategy of automated image annotation and model refinement. We adopted a sequence-to-sequence structure to train Florence-2 to perform versatile and comprehensive vision tasks. Extensive evaluations on numerous tasks demonstrated Florence-2 to be a strong vision foundation model contender with unprecedented zero-shot and fine-tuning capabilities.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们引入了佛罗伦萨-2,这是一个新型的愿景基础模型,它为各种计算机愿景和愿景语言任务提供了统一、快速的代表性。虽然现有的大型愿景模型在转移学习方面十分出色,但它们在努力以简单的指令来完成各种各样的任务,这种能力意味着处理各种空间等级和语义颗粒的复杂性。佛罗伦萨-2旨在将文本作为任务指示,并以文本形式产生可取的结果,无论是字幕、物体探测、地基还是分割。这种多任务学习设置需要大规模、高质量的附加说明的数据。为此,我们共同开发了FLD-5B, 其中包括对1.26亿图像的54亿份综合视觉说明,采用自动图像说明和模型改进的迭代战略。我们采用了一个顺序到顺序的结构来培训佛罗伦萨-2,以完成多种全面的愿景任务。对许多任务的广泛评价表明,佛罗伦萨-2是一个强有力的愿景基础模型,具有前所未有的零弹和微调能力。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Florence-2 用统一 seq2seq 模型和任务 prompt 处理 caption、检测、分割、OCR 等多任务，是“一个模型多种视觉任务”的代表。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 不是为每个任务单独接一个分类头，而是把“任务”也编码成 token：decoder 的输入只给任务 token，随后自回归生成对应任务的输出序列。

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
| segmentation | 图像分割 | 为图像区域或像素生成掩码。 |
| object detection | 目标检测 | 预测目标类别和边界框。 |
| sequence-to-sequence | 序列到序列 | 编码器-解码器把输入序列映射成输出序列。 |
| fine-tuning | 微调 | 在预训练模型上针对下游任务继续训练。 |
| captioning | 图像描述生成 | 输入图像并生成自然语言描述。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → PatchEncoder(4x4) → 64 个视觉 token (B,64,D)
  → TransformerDecoder cross-attention memory
任务 token
  ├─ <CLS>  → 生成 [class_word, EOS]
  └─ <DESC> → 生成 [group_word, class_word, EOS]
→ 统一词表输出头
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
RESULT class_acc=0.3203 class_seq=0.3203 desc_pair=0.3340 desc_seq=0.3340 elapsed=17.72s
```

**中文结果解读：**

- 同一个 decoder 在 `<CLS>` 和 `<DESC>` 两种任务 token 下产生不同长度和结构的序列，说明任务切换有效。
- desc 的首个 token 预测 group（2 类），相对更容易；class token 仍是 10 类难点。
- 训练到第 8 个 epoch 任务仍在小模型和 2048 张 CIFAR 子集上拟合，准确率有限。
- 词级描述 `[group, class]` 是结构化描述，不是自然语言句子。

**局限与差异 / Limitations & differences：**

- Florence-2 使用大规模视觉 backbone、统一 seq2seq、任务 prompt 和完整 caption/box/OCR 词表；
- 本课用小型 PatchEncoder、词级输出 token 和 16 词表；
- 没有检测框坐标、分割 mask、OCR 字符和多任务真实数据；
- 任务序列长度和词级描述均为教学简化。

本地官方实现：`courses/36-florence-2/code/transformers-florence2/`。官方文档：<https://huggingface.co/docs/transformers/en/model_doc/florence2>。

## 7. Reading Questions / 读后问题

1. Florence-2 如何用文本 prompt 切换视觉任务？
2. seq2seq 输出如何同时表示 caption、检测框、分割和 OCR？
3. 为什么统一输出格式比多个任务头更适合多任务？
4. 任务 prompt/任务 token 的表示方式是什么？
5. Florence-2 的限制在哪里？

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
