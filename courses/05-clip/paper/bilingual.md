# Learning Transferable Visual Models From Natural Language Supervision

> 中英双语精读材料 · 第 5 课 `05-clip` · P1 · 跨模态基础

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Learning Transferable Visual Models From Natural Language Supervision
- **中文课程:** 第 5 课 · CLIP
- **Authors:** Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever
- **Venue / 发表:** ICML 2021（2021）
- **arXiv:** [2103.00020](https://arxiv.org/abs/2103.00020)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

State-of-the-art computer vision systems are trained to predict a fixed set of predetermined object categories. This restricted form of supervision limits their generality and usability since additional labeled data is needed to specify any other visual concept. Learning directly from raw text about images is a promising alternative which leverages a much broader source of supervision. We demonstrate that the simple pre-training task of predicting which caption goes with which image is an efficient and scalable way to learn SOTA image representations from scratch on a dataset of 400 million (image, text) pairs collected from the internet. After pre-training, natural language is used to reference learned visual concepts (or describe new ones) enabling zero-shot transfer of the model to downstream tasks. We study the performance of this approach by benchmarking on over 30 different existing computer vision datasets, spanning tasks such as OCR, action recognition in videos, geo-localization, and many types of fine-grained object classification. The model transfers non-trivially to most tasks and is often competitive with a fully supervised baseline without the need for any dataset specific training. For instance, we match the accuracy of the original ResNet-50 on ImageNet zero-shot without needing to use any of the 1.28 million training examples it was trained on. We release our code and pre-trained model weights at https://github.com/OpenAI/CLIP.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

最先进的计算机视觉系统经过培训,可以预测一套固定的预定对象类别。这种有限的监督形式限制了其普遍性和可用性,因为需要额外的标签数据来指定任何其他视觉概念。直接从图像原始文本中学习是一个很有希望的替代办法,它利用了更广泛的监督来源。我们证明,预测哪个标题的简单培训前任务与哪个标题有关,哪些图像是从零到零学习从网上收集的4亿对数据集(图像、文本)的SOTA图像显示的有效和可缩放方式。在培训前,自然语言被用来参考学习的视觉概念(或描述新的),以便能够将模型零发转换到下游任务。我们通过对现有30多个不同的计算机视觉数据集进行基准化研究这一方法的绩效,涵盖OCR、视频中的行动识别、地理定位和许多类型的细微目标分类等任务。模型向大多数任务转移,而且往往具有充分监督的基线,无需任何数据设置具体培训。例如,我们将原始的SR-50号数据库的精确度与我们经过培训的原始的RE-RO-RO-RO-RO-RO-RO-RO-RO-TRI-I-I-S-S-S-RATIEN 需要任何原始的原始的原始S-ROS-I.

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** CLIP 确立了图像-文本对比学习范式，是零样本分类、跨模态检索和 VLM 视觉-语言对齐的基础。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** CLIP 学一个图像-文本共享空间：匹配的图文对余弦相似度高，不匹配的图文对余弦相似度低。训练后，这个空间可以直接拿来做“零样本分类”。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| OCR | 光学字符识别 | 从图像中识别文本字符。 |
| pretraining | 预训练 | 在大规模数据上用通用目标先训练基础模型。 |
| captioning | 图像描述生成 | 输入图像并生成自然语言描述。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图片 → ImageEncoder → image_features (B,D) → L2 归一化
文本 → TextEncoder  → text_features  (B,D) → L2 归一化
                              │
                logits = scale × image_features @ text_featuresᵀ
                              │
                 对角线是正样本，其余是负样本
                              │
          L = (CE(logits, arange(B)) + CE(logitsᵀ, arange(B))) / 2
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_acc=0.3613 elapsed=2.95s
```

**中文结果解读：**

详细结果解读见 `../impl/README.md` 和 `../impl/results.md`。

**局限与差异 / Limitations & differences：**

本仓库是教学最小实现，规模与完整论文不同。

## 7. Reading Questions / 读后问题

1. CLIP 的对比学习目标是什么？为什么需要对称损失？
2. logit scale / temperature 起什么作用？
3. 零样本分类是如何通过 prompt 实现的？
4. 为什么 prompt 模板会显著影响 zero-shot 精度？
5. CLIP 的图文数据噪声带来了哪些局限？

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
