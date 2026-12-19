# Improved Baselines with Visual Instruction Tuning

> 中英双语精读材料 · 第 9 课 `09-llava-1.5` · P1 · VLM 入门

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Improved Baselines with Visual Instruction Tuning
- **中文课程:** 第 9 课 · LLaVA-1.5
- **Authors:** Haotian Liu, Chunyuan Li, Yuheng Li, Yong Jae Lee
- **Venue / 发表:** CVPR 2024（2024）
- **arXiv:** [2310.03744](https://arxiv.org/abs/2310.03744)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Large multimodal models (LMM) have recently shown encouraging progress with visual instruction tuning. In this note, we show that the fully-connected vision-language cross-modal connector in LLaVA is surprisingly powerful and data-efficient. With simple modifications to LLaVA, namely, using CLIP-ViT-L-336px with an MLP projection and adding academic-task-oriented VQA data with simple response formatting prompts, we establish stronger baselines that achieve state-of-the-art across 11 benchmarks. Our final 13B checkpoint uses merely 1.2M publicly available data, and finishes full training in ~1 day on a single 8-A100 node. We hope this can make state-of-the-art LMM research more accessible. Code and model will be publicly available.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

最近大型多式联运模式(LMM)在视觉教学调整方面显示出令人鼓舞的进展,在本说明中,我们表明LLAVA中完全连接的视觉语言跨模式连接器具有惊人的强大和数据效率,只要对LLAVA简单修改,即使用CLIP-VIT-L-336px和MLP投影,加上学术任务导向VQA数据,并配有简单的响应格式化提示,我们就建立了更强大的基线,在11个基准中达到最新水平。我们最后的13B检查站仅使用1.2M公开数据,并在8-A100节点的~1天完成全部培训。我们希望这能让最新的LMMM研究更容易获得。代码和模型将向公众开放。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** LLaVA-1.5 用少量工程改动把简单基线做得很强：MLP projector、学术 VQA 数据、正确的 prompt 格式、更高分辨率。它是做实验时最实用的对照基线。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** LLaVA-1.5 的关键改进之一是用 MLP projector 代替线性 projector，再配合更多学术 VQA 数据、正确 prompt 格式和更高输入分辨率，让简单基线变强。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| vision transformer (ViT) | 视觉 Transformer | 把图像切成 patch 后作为序列建模的视觉骨干。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| instruction tuning | 指令微调 | 使用指令—响应对训练模型遵循任务描述。 |
| visual question answering | 视觉问答 | 根据图像内容回答问题。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
(B,3,32,32)
  → ImageEncoder             (B,128)
  → MLPProjector(128→256→64)  (B,64)
  → output_embeddings.T       (10,64)
  → logits                    (B,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=2.2554 test_acc=0.4219 elapsed=16.59s
```

**中文结果解读：**

详细结果解读见 `../impl/README.md` 和 `../impl/results.md`。

**局限与差异 / Limitations & differences：**

本仓库是教学最小实现，规模与完整论文不同。

## 7. Reading Questions / 读后问题

1. LLaVA-1.5 相比初代 LLaVA 改了哪些关键点？
2. MLP projector 相比线性 projector 为什么更好？
3. 学术 VQA 数据对提升能力有什么作用？
4. 输入分辨率提升的收益和代价分别是什么？
5. 如何设计一个公平的 VLM 微调消融实验？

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
