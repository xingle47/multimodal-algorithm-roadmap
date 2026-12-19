# Attention Is All You Need

> 中英双语精读材料 · 第 1 课 `01-transformer` · P1 · 基础

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Attention Is All You Need
- **中文课程:** 第 1 课 · Transformer
- **Authors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
- **Venue / 发表:** NeurIPS 2017（2017）
- **arXiv:** [1706.03762](https://arxiv.org/abs/1706.03762)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

The dominant sequence transduction models are based on complex recurrent or convolutional neural networks in an encoder-decoder configuration. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over the existing best results, including ensembles by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature. We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

主导序列转换模型以复杂的重复或进化神经网络为基础,以编码器脱coder-decoder配置为主。最有效果的模型还将编码器和解码器通过关注机制连接起来。我们建议了一个新的简单的网络结构,即完全基于关注机制的变异器,完全避免重现和卷发。在两个机器翻译任务上进行的实验显示,这些模型质量优,同时更加平行,培训时间要少得多。我们的模型在WMT 2014 英文到德文翻译任务上达到了28.4 BLEU,改进了现有的最佳结果,包括由2个BLEU组成的组合。在WMT 2014 英文到法文翻译任务上,我们的模型在八个GPU培训了3.5天之后,确定了新的BLEU最新分数为41.8,这是最佳模型培训成本的一小部分。我们显示,变异器通过成功地将它应用到英语选区,用大而有限的培训数据进行分类,从而对其他任务进行了很好的概括。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** VLM 的语言侧几乎都是 Transformer。不掌握 attention、mask 和位置编码，后面的 VLM 只能停留在调包。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 给模型一段字符序列，让它预测下一个字符。训练完成后，模型能根据前文逐步生成文本。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
idx                       (B, T)                字符 id
  │ Embedding
  ▼
token_vectors             (B, T, C)             每个 token 的 C 维向量
  │ + position[:T]
  ▼
x                         (B, T, C)
  │
  ▼
┌──────────── TransformerBlock × 2 ────────────┐
│ LayerNorm                                    │
│   → qkv Linear: (B,T,C) → (B,T,3C)           │
│   → reshape/transpose: Q,K,V = (B,H,T,D)     │
│   → scores = QKᵀ/sqrt(D): (B,H,T,T)          │
│   → causal mask + softmax: (B,H,T,T)         │
│   → attn @ V: (B,H,T,D)                      │
│   → merge heads: (B,T,C) → output Linear      │
│   → dropout → add to x（残差）                │
│ LayerNorm → Linear(4C) → GELU → Linear(C)     │
│   → dropout → add to x（残差）                │
└───────────────────────────────────────────────┘
  │
  ▼
final_norm                (B, T, C)
  │ lm_head: Linear(C, V)
  ▼
logits                    (B, T, V)
  │ 与右移一位的标签算 cross_entropy
  ▼
loss                      标量
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** Tiny Shakespeare

**Metrics (EN):** perplexity, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
Worsce, lett iknd
```

**中文结果解读：**

详细结果解读见 `../impl/README.md` 和 `../impl/results.md`。

**局限与差异 / Limitations & differences：**

本仓库是教学最小实现，规模与完整论文不同。

## 7. Reading Questions / 读后问题

1. 为什么用 scaled dot-product attention？为什么要除以 √d_k？
2. 多头注意力的“多头”解决了什么问题？
3. causal mask 和 padding mask 分别在什么场景使用？
4. 正弦位置编码和可学习位置编码各自的优缺点是什么？
5. Transformer 相比 RNN 的并行性和复杂度优势在哪里？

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
