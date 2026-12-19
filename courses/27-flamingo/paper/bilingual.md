# Flamingo: a Visual Language Model for Few-Shot Learning

> 中英双语精读材料 · 第 27 课 `27-flamingo` · P2 · 架构与对齐

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Flamingo: a Visual Language Model for Few-Shot Learning
- **中文课程:** 第 27 课 · Flamingo
- **Authors:** Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc 等（Google DeepMind）
- **Venue / 发表:** NeurIPS 2022（2022）
- **arXiv:** [2204.14198](https://arxiv.org/abs/2204.14198)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Building models that can be rapidly adapted to novel tasks using only a handful of annotated examples is an open challenge for multimodal machine learning research. We introduce Flamingo, a family of Visual Language Models (VLM) with this ability. We propose key architectural innovations to: (i) bridge powerful pretrained vision-only and language-only models, (ii) handle sequences of arbitrarily interleaved visual and textual data, and (iii) seamlessly ingest images or videos as inputs. Thanks to their flexibility, Flamingo models can be trained on large-scale multimodal web corpora containing arbitrarily interleaved text and images, which is key to endow them with in-context few-shot learning capabilities. We perform a thorough evaluation of our models, exploring and measuring their ability to rapidly adapt to a variety of image and video tasks. These include open-ended tasks such as visual question-answering, where the model is prompted with a question which it has to answer; captioning tasks, which evaluate the ability to describe a scene or an event; and close-ended tasks such as multiple-choice visual question-answering. For tasks lying anywhere on this spectrum, a single Flamingo model can achieve a new state of the art with few-shot learning, simply by prompting the model with task-specific examples. On numerous benchmarks, Flamingo outperforms models fine-tuned on thousands of times more task-specific data.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

能够迅速适应新任务的建模模型,只使用少数附加说明的例子,这是多式联运机学习研究的公开挑战。我们引入了Flamingo(Flamingo),这是一个具有这种能力的视觉语言模型(VLM)的大家庭。我们提出关键的建筑创新建议,以便:(一) 连接强大的先入为主的视觉和语言型模型,(二) 处理任意的视觉和文字间数据,以及(三) 无缝地取用图像或视频作为投入。由于这些模型的灵活性,Flammingo模型可以被训练为大型多式网络公司,其中载有任意的相互脱节的文字和图像,这是将它们置于文本中的关键。我们建议对模型进行彻底评估,探索和测量其迅速适应各种图像和视频任务的能力。其中包括视觉问答等开放式任务,在这种任务中,模型必须回答一个问题;说明任务,评估描述一个场景或事件的能力;以及诸如多选取的模型解析等近身任务,在多选样的解题上进行多式解说。在任何地方用新的具体数据基准进行任务,可以快速地学习。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Flamingo 是 few-shot VLM 的里程碑：视觉编码器 + Perceiver Resampler + 门控交叉注意力 + 冻结 LLM，用交错图文序列处理多图/视频。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 门控交叉注意力的门初始化为 0，因此在训练开始时视觉通路完全关闭，模型等价于原来的语言模型；训练让 gate 逐渐打开，视觉信息才进入文本表示。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| fine-tuning | 微调 | 在预训练模型上针对下游任务继续训练。 |
| captioning | 图像描述生成 | 输入图像并生成自然语言描述。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → PatchEmbed(8x8)                (B,16,64)
  → PerceiverResampler             (B,4,64)
文本 prompt (B,L)
  → 字符 embedding + 位置          (B,L,64)
GatedCrossAttention:
  q = text, kv = 4 个视觉 token
  out = text + tanh(gate) * attn(...)
  → mean pool over text             (B,64)
  → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.9338 test_acc=0.2930 gate_abs=0.0498 elapsed=1.80s
```

**中文结果解读：**

- gate 从 0 增长到 `gate_abs≈0.0498`，说明视觉通路确实被打开了。
- 准确率 29.30% 较低，因为：视觉只经过 4 个 query、文本是固定 prompt、没有自注意力语言模型、所有组件都从零训练。
- 本实验的意义是验证 Flamingo 的 **resampler + gated cross-attention + zero-init gate** 机制，而不是复现 80B 模型的 few-shot 能力。

**局限与差异 / Limitations & differences：**

- 官方 Flamingo 冻结视觉编码器和 LLM；
- 本课所有组件从零训练，以验证门控和梯度；
- 官方有 64 个视觉 query、多个 gated xattn 层和交错图文序列；
- 本课只实现一个 resampler 和一个 gate。

本地复刻：`courses/27-flamingo/code/open_flamingo/`；官方无公开训练代码，参考项目：<https://github.com/mlfoundations/open_flamingo>。

## 7. Reading Questions / 读后问题

1. 为什么 Flamingo 要冻结图像编码器和 LLM？
2. Perceiver Resampler 如何把变长的视觉特征压成固定数量的视觉 token？
3. 门控交叉注意力（gated cross-attention）中的门控为什么初始化为 0？
4. 交错图文序列如何实现多图/视频输入？
5. Flamingo 与 LLaVA 的连接方式有什么本质差别？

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
