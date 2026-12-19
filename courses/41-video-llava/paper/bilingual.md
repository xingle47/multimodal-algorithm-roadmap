# Video-LLaVA: Learning United Visual Representation by Alignment Before Projection

> 中英双语精读材料 · 第 41 课 `41-video-llava` · P2 · 检索与视频

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Video-LLaVA: Learning United Visual Representation by Alignment Before Projection
- **中文课程:** 第 41 课 · Video-LLaVA
- **Authors:** Bin Lin, Yang Ye, Bin Zhu, Jiaxi Cui, Munan Ning, Peng Jin, Li Yuan
- **Venue / 发表:** EMNLP 2024（2023）
- **arXiv:** [2311.10122](https://arxiv.org/abs/2311.10122)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

The Large Vision-Language Model (LVLM) has enhanced the performance of various downstream tasks in visual-language understanding. Most existing approaches encode images and videos into separate feature spaces, which are then fed as inputs to large language models. However, due to the lack of unified tokenization for images and videos, namely misalignment before projection, it becomes challenging for a Large Language Model (LLM) to learn multi-modal interactions from several poor projection layers. In this work, we unify visual representation into the language feature space to advance the foundational LLM towards a unified LVLM. As a result, we establish a simple but robust LVLM baseline, Video-LLaVA, which learns from a mixed dataset of images and videos, mutually enhancing each other. Video-LLaVA achieves superior performances on a broad range of 9 image benchmarks across 5 image question-answering datasets and 4 image benchmark toolkits. Additionally, our Video-LLaVA also outperforms Video-ChatGPT by 5.8%, 9.9%, 18.6%, and 10.1% on MSRVTT, MSVD, TGIF, and ActivityNet, respectively. Notably, extensive experiments demonstrate that Video-LLaVA mutually benefits images and videos within a unified visual representation, outperforming models designed specifically for images or videos. We aim for this work to provide modest insights into the multi-modal inputs for the LLM. Code address: \href{https://github.com/PKU-YuanGroup/Video-LLaVA}

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

大型视觉语言模型(LVLM)提高了视觉语言理解中各种下游任务的性能。 多数现有方法将图像和视频编码成不同的功能空间, 然后作为大语言模型的投入输入。 但是,由于图像和视频缺乏统一的符号化, 即投影前的错配, 大型语言模型(LLLM) 学习来自几个较差的投影层的多模式互动变得很困难。 在这项工作中, 我们将视觉表达方式统一到语言功能空间, 将基础LLM 转化为统一的LVLM。 因此, 我们建立了一个简单而有力的 LVLM 基线, 视频- LLVVVAVA, 从图像和视频的混合数据集中学习, 相互加强。 视频- LLLVAVA在5个图像解析数据集和4个图像基准工具包的9个图像基准中取得了优异性表现。 此外, 我们的视频- LLVAVAVAVA还把视频- ChatGPT 的视频- 格式化为5.8%、9.9%、 18.6%和10.1%的视频- 视频- VIF- LVLVD 的图像模型和图像模型中分别展示展示、MS- VIF- VIG的图像模型和图像- 。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Video-LLaVA 用统一的视觉表征同时处理图像和视频，核心是“先对齐再投影”，让你理解视频 VLM 如何处理帧序列和跨模态空间。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 图像和视频帧分别编码，但最终都经过同一个 projector 变成同一种视觉 token 序列，这样同一个语言模型接口可以同时接收图像和视频。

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
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |
| alignment | 对齐 | 让不同模态或模型的表示与行为保持一致。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → Conv4x4 → 8x8 = 64 tokens (B,64,64)
  → LayerNorm → shared projector → (B,64,64) → mean → head
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
RESULT image_acc=0.3145 video_acc=0.3008 elapsed=4.16s
```

**中文结果解读：**

- 图像和视频输出 token 数都为 64，batch 维、projector 输入输出 shape 一致；
- 共享 projector 的梯度来自两个分支，图像输入和视频输入都能走同一条视觉-语言接口；
- 图像与视频准确率都在 30% 左右，说明共享投影器和分类头可以同时处理两种输入；
- 这里的视频只是图像平移伪帧，分类头是玩具头，不是完整 VLM 生成。

**局限与差异 / Limitations & differences：**

- 官方 Video-LLaVA 基于 LanguageBind 先对齐图像/视频 encoder，再使用共享 projector 接入 7B LLM；
- 本课没有预训练对齐目标，只共享 projector 和分类头；
- 没有语言模型、指令微调、真实视频采样或视频问答；
- 重点是验证共享 projector 的输入 shape、时间位置编码和双分支训练。

本地官方代码：`courses/41-video-llava/code/Video-LLaVA/`；项目：<https://github.com/PKU-YuanGroup/Video-LLaVA>。

## 7. Reading Questions / 读后问题

1. 为什么说图像和视频需要在投影之前统一表示？
2. 帧采样、时间位置编码和视觉 token 如何配合？
3. Video-LLaVA 如何处理长视频的上下文预算？
4. 图像/视频混合数据如何互相增强？
5. 视频 VLM 与图像 VLM 在训练和评测上的额外难点是什么？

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
