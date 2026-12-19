# Sigmoid Loss for Language Image Pre-Training

> 中英双语精读材料 · 第 28 课 `28-siglip` · P2 · 架构与对齐

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Sigmoid Loss for Language Image Pre-Training
- **中文课程:** 第 28 课 · SigLIP
- **Authors:** Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer
- **Venue / 发表:** ICCV 2023 (Oral)（2023）
- **arXiv:** [2303.15343](https://arxiv.org/abs/2303.15343)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We propose a simple pairwise Sigmoid loss for Language-Image Pre-training (SigLIP). Unlike standard contrastive learning with softmax normalization, the sigmoid loss operates solely on image-text pairs and does not require a global view of the pairwise similarities for normalization. The sigmoid loss simultaneously allows further scaling up the batch size, while also performing better at smaller batch sizes. Combined with Locked-image Tuning, with only four TPUv4 chips, we train a SigLiT model that achieves 84.5% ImageNet zero-shot accuracy in two days. The disentanglement of the batch size from the loss further allows us to study the impact of examples vs pairs and negative to positive ratio. Finally, we push the batch size to the extreme, up to one million, and find that the benefits of growing batch size quickly diminish, with a more reasonable batch size of 32k being sufficient. We release our models at https://github.com/google-research/big_vision and hope our research motivates further explorations in improving the quality and efficiency of language-image pre-training.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们建议为语言成像预培训(SigLIP)提供简单配对的Sigmodole损失。 与标准对比学习和软式成像正常化不同, 类成像损失只存在于图像文本配对上, 并不要求对成像相似性进行全球观察。 类成像损失同时允许进一步扩大批量规模, 同时在较小的批量大小上表现更好。 与锁定成像图图象(只有4个TPUv4芯片)相结合, 我们训练SigLiT模型, 在两天内达到84.5%图像网零弹射精度。 批量大小的分解进一步使我们得以研究实例对对双的冲击和负对正比的影响。 最后, 我们把批量大小推向极端, 高达100万, 并发现批量规模扩大的好处迅速缩小, 更合理的批量规模为32k 足够。 我们在 https://github. com/gogle- reear/big_ vision上公布我们的模型, 我们希望我们的研究能进一步探索提高语言前训练的质量和效率。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** SigLIP 把 CLIP 的 softmax/InfoNCE 换成逐对 sigmoid loss，避免全局归一化，使小 batch 训练和更稳定的图像-文本预训练成为可能。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** CLIP 在一个 batch 内做 softmax，每个图文对要和所有其他文本/图像竞争；SigLIP 对每一对图文独立做二分类：对角线是正样本，其他位置是负样本。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| sigmoid loss | sigmoid 损失 | 把全局 softmax 替换为逐对二分类的对比损失。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| pretraining | 预训练 | 在大规模数据上用通用目标先训练基础模型。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32) → ImageEncoder → image_emb (B,64) → L2 normalize
文本 token → TextEncoder → text_emb (B,L,64) → L2 normalize
image_emb @ text_emb.T → similarity (B,B) → SigmoidLoss / SoftmaxLoss
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** R@1, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
RESULT loss=sigmoid batch=4 before_i2t=0.0957 before_t2i=0.1000 i2t=0.2910 t2i=0.4000 elapsed=1.85s
RESULT loss=sigmoid batch=10 before_i2t=0.0957 before_t2i=0.1000 i2t=0.3516 t2i=0.4000 elapsed=1.50s
RESULT loss=softmax batch=4 before_i2t=0.0957 before_t2i=0.1000 i2t=0.2266 t2i=0.4000 elapsed=1.44s
RESULT loss=softmax batch=10 before_i2t=0.0957 before_t2i=0.1000 i2t=0.3633 t2i=0.7000 elapsed=1.49s
```

**中文结果解读：**

详细结果解读见 `../impl/README.md` 和 `../impl/results.md`。

**局限与差异 / Limitations & differences：**

- 官方 SigLIP 使用大规模 ViT 和更大 batch；本课使用小 CNN + 字符级文本编码器；
- 官方 JAX/Flax big_vision 实现；本地 PyTorch 参考 OpenCLIP；
- 官方结论需要更大数据和训练预算才能验证；
- 本课只做 CIFAR 小规模对照实验。

## 7. Reading Questions / 读后问题

1. 为什么 CLIP 的 softmax 对比损失会受到 batch size 影响？
2. sigmoid loss 的 bias 参数为什么存在？去掉会怎样？
3. 逐对二分类损失为什么能处理非对角负样本？
4. SigLIP 与 CLIP 的表示质量、训练稳定性和工程成本如何比较？
5. 什么情况下仍然应该选择 softmax/InfoNCE？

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
