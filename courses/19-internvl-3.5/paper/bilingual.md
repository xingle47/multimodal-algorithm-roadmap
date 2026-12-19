# InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency

> 中英双语精读材料 · 第 19 课 `19-internvl-3.5` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency
- **中文课程:** 第 19 课 · InternVL 3.5
- **Authors:** Weiyun Wang, Zhangwei Gao 等（InternVL Team）
- **Venue / 发表:** arXiv preprint / 技术报告（2025）
- **arXiv:** [2508.18265](https://arxiv.org/abs/2508.18265)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We introduce InternVL 3.5, a new family of open-source multimodal models that significantly advances versatility, reasoning capability, and inference efficiency along the InternVL series. A key innovation is the Cascade Reinforcement Learning (Cascade RL) framework, which enhances reasoning through a two-stage process: offline RL for stable convergence and online RL for refined alignment. This coarse-to-fine training strategy leads to substantial improvements on downstream reasoning tasks, e.g., MMMU and MathVista. To optimize efficiency, we propose a Visual Resolution Router (ViR) that dynamically adjusts the resolution of visual tokens without compromising performance. Coupled with ViR, our Decoupled Vision-Language Deployment (DvD) strategy separates the vision encoder and language model across different GPUs, effectively balancing computational load. These contributions collectively enable InternVL3.5 to achieve up to a +16.0\% gain in overall reasoning performance and a 4.05$\times$ inference speedup compared to its predecessor, i.e., InternVL3. In addition, InternVL3.5 supports novel capabilities such as GUI interaction and embodied agency. Notably, our largest model, i.e., InternVL3.5-241B-A28B, attains state-of-the-art results among open-source MLLMs across general multimodal, reasoning, text, and agentic tasks -- narrowing the performance gap with leading commercial models like GPT-5. All models and code are publicly released.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们引入了InternVL 3. 5, 这是一种开源多式联运模式的新组合, 大大提高了 InternVL 系列的多功能性、推理能力和推导效率。 一个关键的创新是Cascade Enferation Learning (Cascade RL) 框架, 该框架通过一个两阶段过程强化推理: 离线RL 用于稳定趋同, 在线RL 用于改进对齐。 这种粗略到链的培训战略导致下游推理任务( 如MMMMMMMMM和MatthVista) 的重大改进。 为了优化效率, 我们提议建立一个视觉解析路由器(VR) , 动态调整视觉标志的解析。 与 ViR 结合, 我们的解析视野- Languagemental 部署(DVD) 战略将不同 GPUPS 的愿景编码和语言模型分开, 有效平衡计算负荷。 这些贡献使InternVL3.5 达到整个推算模型的+16. 0。 在总体推理学业绩和4.B 之间, 额外的推算模型中, 额外的推算为4.0\ 额外的推算。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** InternVL3.5 更强调通用性、推理和推理效率，适合看开源 VLM 如何向可部署的推理模型演进。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 在线 RL 不再只学“正确标签”，而是让模型自己采样答案，根据奖励更新策略。本课用 CIFAR 分类作为 toy 任务：模型采样类别，答对得 reward=1，再用组归一化 REINFORCE 更新；同时用 KL 惩罚让它不要偏离监督 warmup 得到的参考模型。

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
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| reinforcement learning | 强化学习 | 通过奖励和策略优化训练模型行为。 |
| alignment | 对齐 | 让不同模态或模型的表示与行为保持一致。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
Stage 1: supervised warmup
  图像 → PolicyNet → logits → cross entropy
  得到初始策略和参考模型

Stage 2: online RL
  图像 → PolicyNet → 每个样本采样 G=4 个类别
  reward = 1 (正确) / 0 (错误)
  advantage = (reward - group_mean) / group_std
  loss = -mean(advantage × log_prob) - entropy_coef × entropy + kl_coef × KL(policy || reference)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
after_rl test_loss=1.7459 test_acc=0.3887 elapsed=0.82s
```

**中文结果解读：**

- 在线 RL 后准确率从 38.09% 到 38.87%，有小幅提升；reward 在 0.2578~0.3594 间波动。
- KL 在 0.1575~0.3284 间变化，说明策略在探索和保持参考模型之间来回调整。
- 这是一个极小的 toy RL 实验，不能代表真实 VLM 的推理能力；它验证的是采样、奖励、组归一化、KL 正则的完整数据流。

**局限与差异 / Limitations & differences：**

- 官方用 verifier / reward model 评价复杂多模态推理答案；
- 本课用 10 类分类正确性作为 0/1 奖励；
- 官方使用大规模模型和 verl 训练系统；
- 本课只做 online 阶段，offline MPO 见 17 课。

本地官方代码：`courses/19-internvl-3.5/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 7. Reading Questions / 读后问题

1. InternVL3.5 在推理能力上做了哪些训练/测试改进？
2. 级联式强化学习（cascaded RL）的训练逻辑是什么？
3. 效率优化体现在模型、数据还是推理部署层？
4. 多图、视频、grounding 任务的支持有什么变化？
5. 相较 InternVL3，部署成本如何变化？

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
