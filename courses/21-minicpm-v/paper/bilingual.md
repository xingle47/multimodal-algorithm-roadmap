# MiniCPM-V: A GPT-4V Level MLLM on Your Phone

> 中英双语精读材料 · 第 21 课 `21-minicpm-v` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** MiniCPM-V: A GPT-4V Level MLLM on Your Phone
- **中文课程:** 第 21 课 · MiniCPM-V
- **Authors:** Tianyu Yu, Yuan Yao 等（OpenBMB / 清华大学等）
- **Venue / 发表:** arXiv preprint / 技术报告（2024）
- **arXiv:** [2408.01800](https://arxiv.org/abs/2408.01800)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

The recent surge of Multimodal Large Language Models (MLLMs) has fundamentally reshaped the landscape of AI research and industry, shedding light on a promising path toward the next AI milestone. However, significant challenges remain preventing MLLMs from being practical in real-world applications. The most notable challenge comes from the huge cost of running an MLLM with a massive number of parameters and extensive computation. As a result, most MLLMs need to be deployed on high-performing cloud servers, which greatly limits their application scopes such as mobile, offline, energy-sensitive, and privacy-protective scenarios. In this work, we present MiniCPM-V, a series of efficient MLLMs deployable on end-side devices. By integrating the latest MLLM techniques in architecture, pretraining and alignment, the latest MiniCPM-Llama3-V 2.5 has several notable features: (1) Strong performance, outperforming GPT-4V-1106, Gemini Pro and Claude 3 on OpenCompass, a comprehensive evaluation over 11 popular benchmarks, (2) strong OCR capability and 1.8M pixel high-resolution image perception at any aspect ratio, (3) trustworthy behavior with low hallucination rates, (4) multilingual support for 30+ languages, and (5) efficient deployment on mobile phones. More importantly, MiniCPM-V can be viewed as a representative example of a promising trend: The model sizes for achieving usable (e.g., GPT-4V) level performance are rapidly decreasing, along with the fast growth of end-side computation capacity. This jointly shows that GPT-4V level MLLMs deployed on end devices are becoming increasingly possible, unlocking a wider spectrum of real-world AI applications in the near future.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

最近多式大语言模型(MLLM)的激增从根本上改变了AI研究和行业的景观,为通向下一个AI里程碑的充满希望的道路铺平了光。然而,仍然存在重大挑战,使MLLM无法在现实世界应用中实际应用。最显著的挑战来自运行一个具有大量参数和广泛计算功能的MLLMM的巨大成本。结果,大多数MLMM需要部署在高性能的云层服务器上,这大大限制了其应用范围,如移动、离线、能源敏感和隐私保护情景。在这项工作中,我们介绍了MinCPM-V,这是一套在终端设备上可以部署的高效MLLMMS系列。通过将最新的MLLLM技术纳入建筑、培训前和校准中,最新的MCP-LM-V2.5具有若干显著的特征:(1) 性能强,优于GPT-V-1106、GminiPT Pro和Claude 3,一个超过11个通用标准的全面评价,(2) 强的OCR能力和1.8M-高分辨率图像。在任何方面都可部署的端点上都使用,3 能够令人信的MMM-M-M-M-M-M-M-M-LLM 表现为接近一个稳定速度的低的低速度速度趋势,一个令人信标。在接近的低的低度上,一个稳定的运行,一个稳定的移动速度,一个稳定度,一个可以令人信标值未来,在接近的低度上,可以令人信标度上,在接近的低度上,一个稳定性能率。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** MiniCPM-V 关注端侧和高效多模态理解，适合研究小参数模型如何做高分辨率图像、视频和 OCR。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 高分辨率图像的 patch token 数可能很多，但端侧语言模型的上下文和显存有限。Perceiver Resampler 用少量可学习 query 对图像 token 做交叉注意力，把视觉信息压缩成固定数量的 token。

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
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| multimodal large language model (MLLM) | 多模态大语言模型 | 以 LLM 为骨干并接入视觉等模态的模型。 |
| hallucination | 幻觉 | 模型生成与图像或事实不一致的内容。 |
| alignment | 对齐 | 让不同模态或模型的表示与行为保持一致。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)                 (B,64,64)
  → PerceiverResampler:
      可学习 query (Q,64)
      query + 2D sincos 位置
      image tokens + 2D sincos 位置
      cross-attention                (B,Q,64)
  → mean over queries                (B,64)
  → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final queries=4 test_loss=1.6991 test_acc=0.4023 elapsed=15.70s
final queries=16 test_loss=1.7745 test_acc=0.3477 elapsed=0.79s
final queries=64 test_loss=1.7761 test_acc=0.3379 elapsed=0.80s
```

**中文结果解读：**

- 更多的 query 没有带来更高的准确率，反而略低。原因之一是 CIFAR 只有 2048 张图，query 越少反而形成更强的瓶颈/正则化。
- MiniCPM-V 用 64 个 query 配合大规模预训练和更高分辨率数据，目标是保留高分辨率细节和 OCR 信息；本课 toy 数据不能直接套用这个结论。
- 该实验验证了 query 数、参数量和准确率之间的权衡，也验证了 cross-attention 压缩接口。

**局限与差异 / Limitations & differences：**

- 官方使用 SigLIP-400M 视觉编码器、MiniCPM-2.4B LLM 以及完整多模态预训练；
- 官方 resampler 的 query 数固定为 64，并处理高分辨率图像；
- 本课用小型 CNN + 小 query + CIFAR 分类；
- 没有实现自适应视觉编码、视频 3D-Resampler 和端侧量化部署。

本地官方代码：`courses/21-minicpm-v/code/MiniCPM-V/`，尤其是 `omnilmm/model/resampler.py`；项目：<https://github.com/OpenBMB/MiniCPM-V>。

## 7. Reading Questions / 读后问题

1. MiniCPM-V 如何在较小参数下处理高分辨率图像？
2. 自适应视觉编码和 token 压缩的取舍是什么？
3. 端侧部署需要关注哪些指标：显存、延迟、功耗？
4. MiniCPM-V 的 OCR/多图/视频能力分别依赖什么设计？
5. 8B 级 VLM 在 5090 上与 72B 模型的能力边界在哪？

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
