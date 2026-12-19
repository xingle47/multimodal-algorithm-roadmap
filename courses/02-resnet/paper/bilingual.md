# Deep Residual Learning for Image Recognition

> 中英双语精读材料 · 第 2 课 `02-resnet` · P1 · 基础

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Deep Residual Learning for Image Recognition
- **中文课程:** 第 2 课 · ResNet
- **Authors:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
- **Venue / 发表:** CVPR 2016（2016）
- **arXiv:** [1512.03385](https://arxiv.org/abs/1512.03385)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously. We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions. We provide comprehensive empirical evidence showing that these residual networks are easier to optimize, and can gain accuracy from considerably increased depth. On the ImageNet dataset we evaluate residual nets with a depth of up to 152 layers---8x deeper than VGG nets but still having lower complexity. An ensemble of these residual nets achieves 3.57% error on the ImageNet test set. This result won the 1st place on the ILSVRC 2015 classification task. We also present analysis on CIFAR-10 with 100 and 1000 layers. The depth of representations is of central importance for many visual recognition tasks. Solely due to our extremely deep representations, we obtain a 28% relative improvement on the COCO object detection dataset. Deep residual nets are foundations of our submissions to ILSVRC & COCO 2015 competitions, where we also won the 1st places on the tasks of ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation.

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

深心神经网络更难培训。我们提出了一个剩余学习框架,以方便对比以往更深得多的网络进行培训。我们明确重塑这些层,将其作为与层投入相比的学习剩余功能,而不是学习不参考功能。我们提供了全面的实证证据,表明这些残余网络更容易优化,并且可以从深度的大幅提高中获得准确性。在图像网络数据集上,我们用比VGG网深达152层-8x的深度,但仍然比较复杂。这些残余网的组合在图像网络测试集中实现了3.57%的错误。这一结果赢得了2015年ILSVRC分类任务的第一个位置。我们还介绍了关于CIFAR-10的100层和1000层的分析,这些深度对于许多视觉识别任务至关重要。由于我们非常深入的表述,我们从CO物体探测数据集上取得了28%的相对改进。深残留网是我们向ILSVRC & CO 2015 竞赛提交材料的基础,我们在那里也赢得了图像网络检测、图像网络本地化、CO 2015年竞赛任务的第一位置。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** ResNet 解决了深层网络的退化问题，是 CNN 视觉编码器的基准。理解 residual connection，是后面读 ViT、Swin 和混合视觉编码器的前提。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 普通 CNN 让每一层直接学目标映射 `H(x)`；ResNet 让网络学“在输入上还差多少”，即 `F(x) = H(x) - x`，最后输出 `F(x) + x`。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| segmentation | 图像分割 | 为图像区域或像素生成掩码。 |
| object detection | 目标检测 | 预测目标类别和边界框。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
x → 3x3 Conv → BN → ReLU → 3x3 Conv → BN → (+ shortcut(x)) → ReLU
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.6093 test_acc=0.5176 elapsed=17.21s
```

**中文结果解读：**

详细结果解读见 `../impl/README.md` 和 `../impl/results.md`。

**局限与差异 / Limitations & differences：**

本仓库是教学最小实现，规模与完整论文不同。

## 7. Reading Questions / 读后问题

1. “退化”与“过拟合”有什么区别？ResNet 论文用什么实验区分二者？
2. 残差块的恒等映射为什么让极深网络更容易优化？
3. Bottleneck 结构中 1×1 卷积的作用是什么？
4. ResNet 和 VGG/Plain CNN 的核心差别是什么？
5. 为什么 VLM 的视觉编码器经常继承 ResNet 或 ViT 的预训练权重？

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
