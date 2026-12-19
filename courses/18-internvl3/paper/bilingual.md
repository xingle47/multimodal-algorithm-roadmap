# InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models

> 中英双语精读材料 · 第 18 课 `18-internvl3` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models
- **中文课程:** 第 18 课 · InternVL3
- **Authors:** Jinguo Zhu, Weiyun Wang 等（InternVL Team）
- **Venue / 发表:** arXiv preprint / 技术报告（2025）
- **arXiv:** [2504.10479](https://arxiv.org/abs/2504.10479)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We introduce InternVL3, a significant advancement in the InternVL series featuring a native multimodal pre-training paradigm. Rather than adapting a text-only large language model (LLM) into a multimodal large language model (MLLM) that supports visual inputs, InternVL3 jointly acquires multimodal and linguistic capabilities from both diverse multimodal data and pure-text corpora during a single pre-training stage. This unified training paradigm effectively addresses the complexities and alignment challenges commonly encountered in conventional post-hoc training pipelines for MLLMs. To further improve performance and scalability, InternVL3 incorporates variable visual position encoding (V2PE) to support extended multimodal contexts, employs advanced post-training techniques such as supervised fine-tuning (SFT) and mixed preference optimization (MPO), and adopts test-time scaling strategies alongside an optimized training infrastructure. Extensive empirical evaluations demonstrate that InternVL3 delivers superior performance across a wide range of multi-modal tasks. In particular, InternVL3-78B achieves a score of 72.2 on the MMMU benchmark, setting a new state-of-the-art among open-source MLLMs. Its capabilities remain highly competitive with leading proprietary models, including ChatGPT-4o, Claude 3.5 Sonnet, and Gemini 2.5 Pro, while also maintaining strong pure-language proficiency. In pursuit of open-science principles, we will publicly release both the training data and model weights to foster further research and development in next-generation MLLMs.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们引入了InternVL3,这是InternVL3系列的一个重大进步,具有本地多式联运培训前模式的特色; InternVL3 在一个培训前阶段联合从多种多式联运数据和纯文本公司中获取多式联运和语言能力,而不是将只使用文本的大型语言模式(LLMM)改成支持视觉投入的多式联运大语言模式(MLLM),而是在培训后单一阶段从不同的多式联运数据和纯文本公司中共同获得多式联运和语言能力;这种统一的培训模式有效地解决了传统多模式中通常遇到的复杂和调整挑战;为了进一步提高业绩和可扩展性,InternVL3 纳入了可变视觉位置编码(V2PE),以支持扩大的多式联运环境;使用先进的培训后技术,如监督性微调(SFT)和混合优惠优化(MPOOO),采用测试时间扩展战略,同时优化培训基础设施; 广泛的经验评估表明,InternVL3-78B在多种模式的常规后培训管道中,特别是在MMMMU基准上取得了72.2分分,支持扩大MMMMMMU基准,在新的州和高额研究中建立新的标准,同时建立新的标准,在高额研究中,同时保持高额、高额、高额、高额、高额、高额、高额研究中保持高额、高额、高额研究。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** InternVL3 重点在“原生多模态预训练”和训练/测试配方，适合研究如何把图文混合训练流程做得更干净。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 不同分辨率图像会产生数量不同的 patch token。固定长度的可学习位置表很难同时适配 4×4 和 8×8 网格。本课用归一化的连续二维位置编码，让同一套模型参数处理多种分辨率；并加一个可学习的 `pos_scale` 让位置间隔可调。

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
| pretraining | 预训练 | 在大规模数据上用通用目标先训练基础模型。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| large language model (LLM) | 大语言模型 | 用于文本生成与理解的大规模语言模型。 |
| multimodal large language model (MLLM) | 多模态大语言模型 | 以 LLM 为骨干并接入视觉等模态的模型。 |
| alignment | 对齐 | 让不同模态或模型的表示与行为保持一致。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
32x32 图像 → PatchEmbed(4x4) → 8x8=64 tokens
16x16 图像 → PatchEmbed(4x4) → 4x4=16 tokens

两者都进入同一个 MiniInternVL3：
  tokens + Variable2DPosition(H,W) → TransformerEncoderLayer × 2
  → mean pooling → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final acc32=0.4004 acc16=0.3828 loss32=1.6510 loss16=1.7088 elapsed=18.44s
```

**中文结果解读：**

- 同一个模型能完成两个分辨率的前向和反向，说明位置编码不依赖固定 token 数。
- 32×32 比 16×16 准确率高约 1.8 个百分点，符合“分辨率更高、信息更多”的直觉。
- V2PE 本身不能替代数据与预训练；这里的精度只是小数据集上的可行性验证。

**局限与差异 / Limitations & differences：**

- 官方 V2PE 在 LLM 的位置编码层使用可变位置间隔；
- 本课在视觉编码器入口使用归一化 2D 正弦编码，是一个简化的 V2PE 类比；
- 没有实现 Native Multimodal Pre-Training、MPO 和 Test-Time Scaling；
- 真实 InternVL3 使用更大视觉编码器、LLM 和多阶段数据。

本地官方代码：`courses/18-internvl3/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 7. Reading Questions / 读后问题

1. native multimodal pretraining 与先训练 LLM 再接入视觉有什么差别？
2. V2PE（Variable Visual Position Encoding）有什么作用？
3. 图文混合训练如何处理不同任务的 loss 和模板？
4. test-time scaling 对结果有什么影响？
5. InternVL3 与 InternVL2.5 最关键的变化是什么？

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
