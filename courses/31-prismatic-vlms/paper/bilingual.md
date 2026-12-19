# Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models

> 中英双语精读材料 · 第 31 课 `31-prismatic-vlms` · P2 · 设计与训练配方

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models
- **中文课程:** 第 31 课 · Prismatic VLMs
- **Authors:** Siddharth Karamcheti, Suraj Nair, Ashwin Balakrishna, Percy Liang, Thomas Kollar, Dorsa Sadigh
- **Venue / 发表:** ICML 2024（2024）
- **arXiv:** [2402.07865](https://arxiv.org/abs/2402.07865)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Visually-conditioned language models (VLMs) have seen growing adoption in applications such as visual dialogue, scene understanding, and robotic task planning; adoption that has fueled a wealth of new models such as LLaVa, InstructBLIP, and PaLI-3. Despite the volume of new releases, key design decisions around image preprocessing, architecture, and optimization are under-explored, making it challenging to understand what factors account for model performance $-$ a challenge further complicated by the lack of objective, consistent evaluations. To address these gaps, we first compile a suite of standardized evaluations spanning visual question answering, object localization, and challenge sets that probe properties such as hallucination; evaluations that provide fine-grained insight VLM capabilities. Second, we rigorously investigate VLMs along key design axes, including pretrained visual representations and training from base vs. instruct-tuned language models, amongst others. We couple our analysis with three resource contributions: (1) a unified framework for evaluating VLMs, (2) optimized, flexible training code, and (3) checkpoints for all models, including a family of VLMs at the 7-13B scale that strictly outperform InstructBLIP and LLaVa v1.5, the state-of-the-art in open VLMs.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

视像化语言模型(VLMS)在视觉对话、现场理解和机器人任务规划等应用中日益被采用;采用新模型,如LalaVa、SporterBLIP和PALI-3。尽管新释放大量,但围绕图像预处理、建筑和优化的关键设计决策却未得到充分探讨,因此难以理解模型性能因素是什么因素,因为缺乏客观、一致的评价而使模型性能更加复杂。为了弥补这些差距,我们首先汇编了一套标准化评价,涵盖视觉问题回答、对象定位和挑战组,以探测幻觉等特性;评价提供了精细精细的洞察VLMM能力。第二,我们严格调查关键设计轴沿线的VLMS,包括事先经过训练的视觉表现和培训,以及来自基础与指示调整的语言模型等。我们的分析与三项资源贡献相结合:(1) 评价VLMS、(2)优化、灵活培训代码和(3)所有模型的检查点,包括7-13B级VLMS家庭,严格地标出VLMS-LMS-VA-S-S-S-PAR-S-S-S-LMS-S-S-LA-S-S-LA-S-S-S-S-S-S-LAs-S-Bs-S-S-S-S-S-SAR-SAR-S-S-L-S-S-S-S-S-S-S-S-S-S-S-LA-LAS-S-S-L-S-LA-S-S-S-S-S-S-L-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-S-L-L-S-S-S-L-S-L-L-L-L-S-S-S-S-S-S-S-L-L-L-L-L-S-L-L-S-S-S-S-S-S-L-L-S-L-L-S-S-L-S-L-S-S-S-S-L-L-S-S-S-S-S-S-S-L-L-

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** 这篇论文用控制变量法系统比较视觉 backbone、像素预处理、projector、LLM 和训练数据，把“为什么 VLM 有效”从经验判断变成了有证据的设计空间研究。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 控制变量：保持图像输入、训练数据、优化器和语言 Transformer 不变，只改两个设计维度： 1. projector：`Linear` 还是 `MLP`； 2. visual token 数：4、16 还是 64。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| visual question answering | 视觉问答 | 根据图像内容回答问题。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| hallucination | 幻觉 | 模型生成与图像或事实不一致的内容。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4, d_vision=128)      (B,64,128)
  → TokenCompressor(target K)          (B,K,128)
  → Projector (linear / MLP)           (B,K,64)
prompt → char embedding                (B,L,64)
  → [CLS] + visual + prompt
  → 固定语言骨干 TransformerEncoderLayer × 2
  → [CLS] → Linear(64,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
RESULT projector=linear tokens=4 params=89,354 test_acc=0.3125 elapsed=16.20s
RESULT projector=linear tokens=16 params=89,354 test_acc=0.3223 elapsed=0.81s
RESULT projector=linear tokens=64 params=89,354 test_acc=0.3418 elapsed=0.80s
RESULT projector=mlp tokens=4 params=93,514 test_acc=0.2441 elapsed=0.83s
RESULT projector=mlp tokens=16 params=93,514 test_acc=0.2930 elapsed=0.83s
RESULT projector=mlp tokens=64 params=93,514 test_acc=0.3125 elapsed=0.84s
```

**中文结果解读：**

- 在固定语言骨干下，visual token 从 4 增加到 64，两种 projector 的准确率都上升，说明本任务中保留更多视觉信息更重要。
- 在本小数据、5 epoch 预算下，linear projector 在所有 token 数下都优于 MLP；MLP 多出的参数没有带来收益，反而可能更难优化/更易过拟合。
- 这只是一组固定预算消融，不能证明“linear 永远更好”；真实 Prismatic 结论依赖更大规模训练和完整数据配方。
- 参数量差异很小（约 4k），但结果仍体现 projector 和 token 数的交互。

**局限与差异 / Limitations & differences：**

- 官方 Prismatic 系统比较视觉 backbone、图像分辨率、projector、LLM 和数据配方；
- 本课只固定 d_vision=128、d_model=64 和 2 层语言骨干，改变 projector 与 token 数；
- 没有使用真正的 LLM，也不是完整 VLM 生成；
- 训练预算极小，结果用于教学和实验方法，不用于论文结论复现。

本地官方代码：`courses/31-prismatic-vlms/code/prismatic-vlms/`；项目：<https://github.com/TRI-ML/prismatic-vlms>。

## 7. Reading Questions / 读后问题

1. 视觉 backbone 的选择、像素预处理和 projector 分别贡献多少？
2. 为什么控制变量实验比单纯堆参数更有价值？
3. 如何定义公平的 VLM 评测协议？
4. 视觉特征分辨率、token 数与语言模型规模之间如何权衡？
5. 如果你只能改一个设计变量，应该改什么？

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
