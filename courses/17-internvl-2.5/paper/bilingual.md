# Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling

> 中英双语精读材料 · 第 17 课 `17-internvl-2.5` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling
- **中文课程:** 第 17 课 · InternVL 2.5
- **Authors:** Zhe Chen 等（InternVL Team）
- **Venue / 发表:** arXiv preprint / 技术报告（2024）
- **arXiv:** [2412.05271](https://arxiv.org/abs/2412.05271)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We introduce InternVL 2.5, an advanced multimodal large language model (MLLM) series that builds upon InternVL 2.0, maintaining its core model architecture while introducing significant enhancements in training and testing strategies as well as data quality. In this work, we delve into the relationship between model scaling and performance, systematically exploring the performance trends in vision encoders, language models, dataset sizes, and test-time configurations. Through extensive evaluations on a wide range of benchmarks, including multi-discipline reasoning, document understanding, multi-image / video understanding, real-world comprehension, multimodal hallucination detection, visual grounding, multilingual capabilities, and pure language processing, InternVL 2.5 exhibits competitive performance, rivaling leading commercial models such as GPT-4o and Claude-3.5-Sonnet. Notably, our model is the first open-source MLLMs to surpass 70% on the MMMU benchmark, achieving a 3.7-point improvement through Chain-of-Thought (CoT) reasoning and showcasing strong potential for test-time scaling. We hope this model contributes to the open-source community by setting new standards for developing and applying multimodal AI systems. HuggingFace demo see https://huggingface.co/spaces/OpenGVLab/InternVL

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

在这项工作中,我们深入探讨模型规模与业绩之间的关系,系统探讨愿景编码器、语言模型、数据集大小和测试时间配置方面的业绩趋势;通过广泛评价一系列基准,包括多纪律推理、文件理解、多图像/视频理解、现实世界理解、多模式幻觉检测、视觉定位、多语言能力和纯语言处理、2.5国际自愿实验室展示竞争性业绩,与GPT-4o和Claude-3.5-Sonnet等主要商业模型相对应。值得注意的是,我们的模型是第一个开放源MLLMS,在MMMMMU基准上超过70%,通过链-Thought(Cot)推理和显示测试时间缩放潜力达到3.7点的改进。我们希望这一模型通过制定开发和应用新的标准来为开放源社区做出贡献。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** InternVL 2.5 把改进拆成 model、data 和 test-time scaling 三条线，并推出多尺寸模型，便于做对照实验。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 普通对比学习/分类只告诉模型“这个类是什么”。偏好优化还告诉模型“在 A 和 B 中，A 更好”。本课对每张 CIFAR 图像构造一个正确 caption 和一个错误 caption，用 pairwise preference loss 训练图文打分器。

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
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |
| multimodal large language model (MLLM) | 多模态大语言模型 | 以 LLM 为骨干并接入视觉等模态的模型。 |
| hallucination | 幻觉 | 模型生成与图像或事实不一致的内容。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 → ImageEncoder → image_vec (B,D)
正确文本 → TextEncoder → chosen_vec (B,D)
错误文本 → TextEncoder → rejected_vec (B,D)

s_chosen  = cosine(image_vec, chosen_vec)
s_rejected = cosine(image_vec, rejected_vec)

loss = -log sigmoid(beta * (s_chosen - s_rejected))
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final ranking_acc=0.3594 elapsed=3.67s
```

**中文结果解读：**

- 偏好损失确实带来了 10 类匹配能力的提升（9.57% → 35.94%）。
- 这个模型很小、文本编码器简单、训练步数少，因此准确率有限。
- MPO 的作用重点是学习“相对偏好”，这与纯分类/对比训练不同；真实 InternVL 2.5 还会结合数据缩放和 test-time scaling。

**局限与差异 / Limitations & differences：**

- 官方 MPO 处理的是多模态模型生成回答的偏好，通常配合更大模型和数据；
- 本课用类文本作为 chosen/rejected，用余弦相似度代替 LLM 输出概率；
- 没有实现多尺寸模型、data scaling 和 test-time scaling；
- 评估只做 10 类匹配排名，没有做开放域生成。

本地官方代码：`courses/17-internvl-2.5/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 7. Reading Questions / 读后问题

1. Model scaling、data scaling 和 test-time scaling 分别指什么？
2. MPO（Multimodal Preference Optimization）解决什么问题？
3. 多尺寸模型如何帮助选择部署方案？
4. 为什么说数据质量比单纯增加数据量更重要？
5. InternVL 2.5 的性能提升来自哪些部分？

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
