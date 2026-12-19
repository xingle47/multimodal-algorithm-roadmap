# Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation

> 中英双语精读材料 · 第 38 课 `38-janus` · P2 · 统一与全模态

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation
- **中文课程:** 第 38 课 · Janus
- **Authors:** Chengyue Wu, Xiaokang Chen, Zhiyu Wu, Yiyang Ma, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie, Xingkai Yu, Chong Ruan, Ping Luo
- **Venue / 发表:** CVPR 2025（2024）
- **arXiv:** [2410.13848](https://arxiv.org/abs/2410.13848)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

In this paper, we introduce Janus, an autoregressive framework that unifies multimodal understanding and generation. Prior research often relies on a single visual encoder for both tasks, such as Chameleon. However, due to the differing levels of information granularity required by multimodal understanding and generation, this approach can lead to suboptimal performance, particularly in multimodal understanding. To address this issue, we decouple visual encoding into separate pathways, while still leveraging a single, unified transformer architecture for processing. The decoupling not only alleviates the conflict between the visual encoder's roles in understanding and generation, but also enhances the framework's flexibility. For instance, both the multimodal understanding and generation components can independently select their most suitable encoding methods. Experiments show that Janus surpasses previous unified model and matches or exceeds the performance of task-specific models. The simplicity, high flexibility, and effectiveness of Janus make it a strong candidate for next-generation unified multimodal models.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

在本文中,我们引入了“Janus”,这是一个统一多式联运理解和生成的自动递减框架。先前的研究往往依赖一个单一的视觉编码器来完成两个任务,例如变色龙。然而,由于多式联运理解和生成所要求的信息颗粒程度不同,这种方法可能导致业绩不理想,特别是在多式联运理解方面。为解决这一问题,我们将视觉编码分解为不同的路径,同时仍然利用单一的、统一的变压器结构进行处理。这种脱钩不仅缓解视觉编码器在理解和生成方面的作用之间的冲突,而且增强框架的灵活性。例如,多式联运理解和生成组件都可以独立选择最合适的编码方法。实验表明,Janus超越了以往的统一模型,匹配或超过特定任务模型的性能。Janus的简单性、高度灵活性和有效性使得它成为下一代统一多式联运模型的强大候选者。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Janus 指出“理解”和“生成”对视觉表征的要求不同，因此解耦两条视觉编码路径，再交给共享 Transformer 处理。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 同一张图分别送入 understanding encoder 和 generation encoder；两路 token 拼接后由共享 Transformer 联合处理，再分别用于分类和图像重建。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| autoregressive | 自回归 | 按顺序根据前文预测下一个 token。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  ├─ UnderstandingEncoder → 64 semantic tokens (B,64,64)
  └─ GenerationEncoder    → 64 generation tokens (B,64,64)
                 ↓
      concat + type_embedding + pos_embedding
                 ↓
          Shared Transformer × 2  (B,128,64)
                 ├─ 前 64 token → mean pool → Linear → 10 类
                 └─ 后 64 token → GenerationDecoder → (B,3,32,32)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, MSE, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
RESULT test_acc=0.3984 test_mse=0.0757 elapsed=2.24s
```

**中文结果解读：**

- 两条分支的 loss 都对共享 Transformer 产生了梯度，说明共享参数同时被理解和生成任务训练；
- 两个 encoder 都收到梯度，解耦结构和梯度通路成立；
- 分类 39.84% 高于随机 10%；重建 MSE 0.0757 说明生成分支确实能恢复图像；
- 这里的“生成”是连续图像 MSE 重建，不是 Janus 的离散 visual tokenizer 自回归/生成解码。

**局限与差异 / Limitations & differences：**

- 官方 Janus 使用真实理解 encoder（如 SigLIP）和生成 tokenizer（如 VQ）及大规模多模态训练；
- 本课用两个小卷积 encoder 和重建 decoder 代替真实 tokenizer；
- 共享 Transformer 仅 2 层 64 维；没有文本理解、指令生成和真实图像生成；
- 本课目标是验证双路编码 + 共享 Transformer 的梯度与形状。

本地官方代码：`courses/38-janus/code/Janus/`；项目：<https://github.com/deepseek-ai/Janus>。

## 7. Reading Questions / 读后问题

1. 为什么理解和生成可能需要不同的视觉编码器？
2. Janus 的共享 Transformer 如何处理两条视觉输入路径？
3. 解耦视觉编码与统一 token 空间矛盾吗？
4. 生成解码器如何把离散视觉 token 还原成图像？
5. Janus-Pro 在数据和模型规模上改进了什么？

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
