# An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale

> 中英双语精读材料 · 第 3 课 `03-vit` · P1 · 基础

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
- **中文课程:** 第 3 课 · ViT
- **Authors:** Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby
- **Venue / 发表:** ICLR 2021（2021）
- **arXiv:** [2010.11929](https://arxiv.org/abs/2010.11929)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

While the Transformer architecture has become the de-facto standard for natural language processing tasks, its applications to computer vision remain limited. In vision, attention is either applied in conjunction with convolutional networks, or used to replace certain components of convolutional networks while keeping their overall structure in place. We show that this reliance on CNNs is not necessary and a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks. When pre-trained on large amounts of data and transferred to multiple mid-sized or small image recognition benchmarks (ImageNet, CIFAR-100, VTAB, etc.), Vision Transformer (ViT) attains excellent results compared to state-of-the-art convolutional networks while requiring substantially fewer computational resources to train.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

虽然变换器结构已成为自然语言处理任务的实际标准,但其对计算机视觉的应用仍然有限,在愿景方面,注意力要么与革命网络一起应用,要么用于取代革命网络的某些组成部分,同时保持其总体结构。我们表明,这种对CNN的依靠没有必要,直接用于图像补丁序列的纯变压器在图像分类任务方面效果很好。在对大量数据进行预先培训并转移到多个中等或小型图像识别基准(IMageNet、CIFAR-100、VTAB等)时,愿景变换器(VT)与最先进的革命网络相比,取得了优异的结果,同时需要大量计算资源来培训。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** ViT 把图像切成 patch 当作 token，是几乎所有 VLM 视觉编码器的共同起点。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** ViT 把图像按 patch 切开，每个 patch 当作一个“词”，再用 Transformer 处理这条 token 序列。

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
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
image (B,3,32,32)
  → Conv2d(kernel=P, stride=P)  # 无重叠 patch 投影
  → (B, d_model, 8, 8)
  → flatten + transpose
  → patch tokens (B, 64, d_model)
  → prepend [CLS] token
  → add positional embedding
  → Transformer encoder × N
  → 取 [CLS] 的表示 → Linear → classes
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.6637 test_acc=0.3984 elapsed=16.93s
```

**中文结果解读：**

详细结果解读见 `../impl/README.md` 和 `../impl/results.md`。

**局限与差异 / Limitations & differences：**

本仓库是教学最小实现，规模与完整论文不同。

## 7. Reading Questions / 读后问题

1. 一张图是怎样变成一串 token 的？patch size 如何影响显存和效果？
2. class token 和全局池化有什么差别？
3. ViT 为什么在大规模预训练后才会超过 CNN？
4. 分辨率变化时位置编码如何处理？
5. ViT 的 self-attention 计算复杂度是什么？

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
