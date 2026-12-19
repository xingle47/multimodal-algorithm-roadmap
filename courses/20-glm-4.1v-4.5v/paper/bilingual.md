# GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning

> 中英双语精读材料 · 第 20 课 `20-glm-4.1v-4.5v` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
- **中文课程:** 第 20 课 · GLM-4.1V / GLM-4.5V
- **Authors:** GLM-V Team（Zhipu AI / Z.ai）
- **Venue / 发表:** arXiv preprint / 技术报告（2025）
- **arXiv:** [2507.01006](https://arxiv.org/abs/2507.01006)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We present GLM-4.1V-Thinking, GLM-4.5V, and GLM-4.6V, a family of vision-language models (VLMs) designed to advance general-purpose multimodal understanding and reasoning. In this report, we share our key findings in the development of the reasoning-centric training framework. We first develop a capable vision foundation model with significant potential through large-scale pre-training, which arguably sets the upper bound for the final performance. We then propose Reinforcement Learning with Curriculum Sampling (RLCS) to unlock the full potential of the model, leading to comprehensive capability enhancement across a diverse range of tasks, including STEM problem solving, video understanding, content recognition, coding, grounding, GUI-based agents, and long document interpretation. In a comprehensive evaluation across 42 public benchmarks, GLM-4.5V achieves state-of-the-art performance on nearly all tasks among open-source models of similar size, and demonstrates competitive or even superior results compared to closed-source models such as Gemini-2.5-Flash on challenging tasks including Coding and GUI Agents. Meanwhile, the smaller GLM-4.1V-9B-Thinking remains highly competitive-achieving superior results to the much larger Qwen2.5-VL-72B on 29 benchmarks. We open-source both GLM-4.1V-9B-Thinking and GLM-4.5V. We further introduce the GLM-4.6V series, open-source multimodal models with native tool use and a 128K context window. A brief overview is available at https://z.ai/blog/glm-4.6v. Code, models and more information are released at https://github.com/zai-org/GLM-V.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们提出GLM-4.1V-Tinking、GLM-4.5V和GLM-4.6V,这是一套旨在推进通用多式联运理解和推理的视觉语言模型(VLMM),在本报告中,我们分享了我们在制订以推理为中心的培训框架方面的主要结论。我们首先开发了一种有能力的视觉基础模型,通过大规模培训前培训具有巨大的潜力,这或许可以为最终的绩效设定上限。然后,我们提议用课程抽样强化学习(RLCS)来释放该模型的全部窗口潜力,导致在一系列任务中全面增强能力,包括STEM 问题解决、视频理解、内容识别、编码、定位、基于图形的代理和长文件解释。在一项涉及42个公共基准的全面评价中,GLM-4.5VV在类似规模的开源模型中几乎实现最先进的业绩,并且与Gemini-2.5-LM-Flax-Frainal-Flax等封闭源模型相比,显示竞争性甚至更高的结果。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** 这条线强调可扩展的强化学习和多模态推理，适合关注 VLM 的 reasoning、GUI Agent、grounding 方向。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 普通 RL 对所有样本均匀采样。RLCS 把训练任务按难度排序，先用容易的任务建立策略，再逐渐加入更难的类别。这样可以减少一开始奖励太稀疏的问题。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| visual grounding | 视觉定位 | 将文本短语对应到图像中的区域或对象。 |
| pretraining | 预训练 | 在大规模数据上用通用目标先训练基础模型。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| reinforcement learning | 强化学习 | 通过奖励和策略优化训练模型行为。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
Stage 1: supervised warmup
  小 CNN → logits → cross entropy

用监督模型计算每个类别的平均 loss：
  loss 越低 = 越容易
  order = [automobile, dog, ship, truck, ...]

Stage 2: RLCS online RL
  curriculum_stage 1: active_classes = 前 4 个容易类，50 steps
  curriculum_stage 2: active_classes = 前 6 个，50 steps
  curriculum_stage 3: active_classes = 前 8 个，50 steps
  curriculum_stage 4: 全部 10 个，50 steps

每个 RL step：
  采样 G=4 个动作 → reward=正确/错误
  advantage = (reward - group_mean) / group_std
  loss = -advantage * log_prob + 0.1 * KL(policy || reference)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_acc=0.3789 elapsed=0.97s
```

**中文结果解读：**

- 监督 warmup 后准确率 33.79%，课程 RL 后提升到 37.89%。
- 阶段 1 开始只学 4 个容易类，所以整体测试准确率暂时降低到 24.61%；随着更多类别加入，准确率回升到 33.79%、35.94%、37.89%。
- 这说明公开类别增加后，模型最后确实覆盖了更宽的任务。
- 这个 toy 实验不能复现 GLM-4.1V 的真实推理能力，但验证了 curriculum sampling + policy gradient + KL 的训练路径。

**局限与差异 / Limitations & differences：**

- 官方奖励来自多任务 VLM 验证器，不只是类别正确性；
- 官方有复杂的 GUI、OCR、grounding、图表等任务及大规模模型；
- 本课使用 CIFAR 类别作为任务，用训练 loss 估计难度；
- 没有实现 VLM reward system 的完整判定逻辑；官方代码见本地 `glmv_reward/`。

本地官方代码：`courses/20-glm-4.1v-4.5v/code/GLM-V/`；项目：<https://github.com/zai-org/GLM-V>。

## 7. Reading Questions / 读后问题

1. GLM-4.1V-Thinking 与 GLM-4.5V 的定位有什么差别？
2. 课程式强化学习（curriculum RL）如何安排训练难度？
3. 多模态 RL 的 reward 如何设计？会不会奖励到格式而不是内容？
4. GUI Agent、grounding、OCR 任务如何统一到同一个模型？
5. reasoning 模式带来的质量提升与延迟代价如何权衡？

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
