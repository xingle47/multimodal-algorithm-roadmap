# Show-o: One Single Transformer to Unify Multimodal Understanding and Generation

> 中英双语精读材料 · 第 37 课 `37-show-o` · P2 · 统一与全模态

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Show-o: One Single Transformer to Unify Multimodal Understanding and Generation
- **中文课程:** 第 37 课 · Show-o
- **Authors:** Jinheng Xie, Weijia Mao, Zechen Bai, David Junhao Zhang, Weihao Wang, Kevin Qinghong Lin, Yuchao Gu, Zhijie Chen, Zhenheng Yang, Mike Zheng Shou
- **Venue / 发表:** ICLR 2025（2024）
- **arXiv:** [2408.12528](https://arxiv.org/abs/2408.12528)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We present a unified transformer, i.e., Show-o, that unifies multimodal understanding and generation. Unlike fully autoregressive models, Show-o unifies autoregressive and (discrete) diffusion modeling to adaptively handle inputs and outputs of various and mixed modalities. The unified model flexibly supports a wide range of vision-language tasks including visual question-answering, text-to-image generation, text-guided inpainting/extrapolation, and mixed-modality generation. Across various benchmarks, it demonstrates comparable or superior performance to existing individual models with an equivalent or larger number of parameters tailored for understanding or generation. This significantly highlights its potential as a next-generation foundation model. Code and models are released at https://github.com/showlab/Show-o.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们展示了一个统一的变压器,即“Show-o”,它统一了多式联运的理解和生成。与完全自动递减模型不同,“Show-o”统一了自动递减和(discrete)扩散模型,以便适应性地处理各种混合模式的投入和产出。该统一模型灵活地支持各种视觉语言任务,包括视觉问答、文本到图像生成、文本引导的油漆/外推和混合模式生成。它通过各种基准,显示了与现有个人模型的可比或优异性,现有模型有同等或较多的、适合理解或生成的参数。这凸显了其作为下一代基础模型的潜力。代码和模型在https://github.com/showlab/Show-o上发布。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Show-o 用一个 Transformer 同时做多模态理解（自回归）和图像生成（离散扩散），是理解“统一理解与生成”路线的重要论文。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 理解分支用“看图像 + 文本前缀，下一 token 自回归预测”训练；生成分支用“文本条件 + 随机 mask 的图像 token，重构被 mask token”训练。两者共享同一套 Transformer 参数，但用不同的输入序列和损失。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| discrete diffusion | 离散扩散 | 在离散 token 上做掩码/去噪的生成建模。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| autoregressive | 自回归 | 按顺序根据前文预测下一个 token。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
理解：input  = [全部图像 token] + [文本 token]
      output = text_head → 预测下一个文本 token

生成：input  = [文本条件 token] + [随机 mask 的图像 token]
      output = image_head → 重构被 mask 的图像颜色 token
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
RESULT text_acc=0.8714 image_acc=0.4806 elapsed=18.05s
```

**中文结果解读：**

- 两条损失都成功反传到共享 `token_embedding`，说明自回归头和掩码重构头可以同时训练；
- 图像 token 只来自 4×4 patch 的平均 RGB，信息损失大，所以 image token 重构上限有限；
- text acc 是字符级 token 准确率，不等于整句完全正确；
- `image_acc` 是在固定 checkerboard mask 上的 masked token 类别准确率，不是 FID 等生成指标。

**局限与差异 / Limitations & differences：**

- 官方 Show-o 使用大规模 VQ tokenizer、预训练 Transformer 和真实图像生成训练；
- 本课用 RGB 颜色量化代替 VQ codebook，用 2 层小 Transformer 和 CIFAR 小数据；
- 没有实现离散扩散采样调度、CFG、生成质量评测和 Show-o2 版本；
- 注意力掩码和双头对应的是最小原理验证，不是完整训练配方。

本地官方代码：`courses/37-show-o/code/Show-o/`；项目：<https://github.com/showlab/Show-o>。

## 7. Reading Questions / 读后问题

1. 自回归建模和离散扩散建模分别适合什么模态？
2. Show-o 如何在一个 Transformer 中切换两种建模方式？
3. 图像离散 token 与文本 token 如何共享词表/位置空间？
4. 统一理解与生成时，loss 如何加权？
5. Show-o 与纯自回归统一模型（如 Chameleon/Janus）的差异是什么？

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
