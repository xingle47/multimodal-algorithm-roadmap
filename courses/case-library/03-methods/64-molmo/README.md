# 64 · Molmo & PixMo

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models**

> **提示**：Molmo 的 7B 权重约 30GB；本课先实现 pointing head 的原理验证，权重下载按显存/磁盘预算决定。

## 先修

无

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

Molmo/PixMo 把“开放权重 + 开放数据 + pointing 能力”放在一起，重点看如何不依赖闭源 VLM 生成数据，以及模型如何输出图像坐标。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Molmo 与 PixMo 把“开放权重 + 开放数据 + pointing 能力”放在一起：前者是模型，后者是数据与数据构建流程。课程问题包括：Molmo 与 PixMo 分别解决“模型”与“数据”的什么问题；pointing 输出如何参数化，与 grounding 的坐标文本有什么不同；完全开放的数据如何避免训练数据来自闭源模型；Molmo 的视觉编码器和连接器设计是什么；开放数据在许可、清洗和评测上有什么额外成本。机制实验在 CIFAR-10 上预测单个点，比较归一化坐标回归与 $16\times16$ 网格分类。

## 2. 前置知识

需要坐标回归、sigmoid、均方误差（MSE）、分类交叉熵、网格离散化与归一化坐标；理解图像像素坐标 $(x,y)$ 与归一化到 $[0,1]$ 的差别。还需要知道 pointing 与 grounding：grounding 通常指把文本指代落到框或点，top-down 检测模型会给框，VLM 也可以生成坐标文本；pointing 强调模型直接输出图中位置。

## 3. 核心概念与公式

本课没有真实 pointing 标注，因此用“最亮 10% 像素的质心”作为伪目标：设图像亮度 $b(i,j)$ 为 RGB 三通道均值，取亮度最高的 $k=\max(1,\lfloor HW/10\rfloor)$ 个像素，坐标集合记为 $S$，则

$$
x^{*}=\frac{1}{k}\sum_{(i,j)\in S}\frac{j}{W-1},\qquad y^{*}=\frac{1}{k}\sum_{(i,j)\in S}\frac{i}{H-1}
$$

这是图像条件的目标，能验证坐标监督与输出接口，但不是语义物体中心。

回归头：特征 $f\in\mathbb{R}^{64}$，$\hat{p}=\sigma(W f+b)\in[0,1]^2$，训练用 MSE $L=\|\hat{p}-p^{*}\|_2^2$（本课 run.py 实现）。网格头：输出 256 个 logits，$L=-\log\mathrm{softmax}(o)[c^{*}]$，其中 $c^{*}=\mathrm{row}\cdot G+\mathrm{col}$，$\mathrm{row}=\lfloor y^{*}\cdot G\rfloor$、$\mathrm{col}=\lfloor x^{*}\cdot G\rfloor$，推理时取 argmax 再还原坐标 $x=(\mathrm{col}+0.5)/G$、$y=(\mathrm{row}+0.5)/G$。$G=16$ 时每格约 $2\times2$ 像素，离散化误差不可避免；回归头输出连续值但需优化坐标误差。

Pointing 与“生成坐标文本”不同：后者把数字转成字符 token，受分词、长度与格式影响；pointing 可以直接用回归头/网格头或专用坐标 token 输出。官方 Molmo 在大规模 PixMo pointing 数据上训练，并使用文本与坐标 token 生成，本课将其简化成小 CNN 的两个头。PixMo 通过开放采集与人工标注构建，强调不依赖闭源 VLM 生成训练数据；这避免了“学生模型复制教师模型”的许可与可信度问题。

## 4. 模型结构 / 算法流程与数据流

`ImageEncoder` 为小 CNN：Conv(3→32,s=2)→BN→ReLU→Conv(32→64,s=2)→BN→ReLU→Conv(64→64,k=3)→ReLU→AdaptiveAvgPool(1,1)，输入 $(B,3,32,32)$ 输出 $(B,64)$。`PointingNet` 有两种模式：reg 用 `Linear(64→2)` 加 sigmoid 输出 $(B,2)$；grid 用 `Linear(64→256)` 输出 $(B,256)$，并由 `grid_to_coord` 取 argmax 转坐标。参数量分别为 56,642 与 73,152。真实 Molmo 还包含视觉编码器、连接器与自回归语言模型，pointing 与文本共享同一个生成过程。

## 5. 训练目标与推理流程

`run.py` 先由图像算出伪点 $(B,2)$，标准化图像后训练 8 epochs，batch=64，AdamW、lr=2e-3、weight_decay=1e-4；reg 模式用 MSE，grid 模式用交叉熵。评估时对测试集预测坐标，计算归一化坐标欧氏误差的均值，并乘以 32 得到像素误差（因为输入 $32\times32$）。`results.md` 给出目标均值 $(0.497,0.440)$、标准差 $(0.145,0.220)$；reg 归一化误差 0.1205、像素误差 3.86；grid 归一化误差 0.2024、像素误差 6.48。推理就是输入图像直接得到坐标（或网格索引）。

## 6. 关键设计取舍与常见误区

回归与网格各有取舍：回归直接优化连续坐标、参数少，但需要处理坐标尺度与饱和；网格把问题变成分类、能表达多峰分布，却受离散化误差和类别不平衡影响，且 $16\times16$ 网格对 $32\times32$ 图像已很粗。本课 grid 误差更大且参数更多，符合这一直觉。第二，伪点来自亮度质心，不能代表真实 pointing 能力；更高亮度不一定是语义目标。第三，归一化坐标与像素误差的换算依赖图像尺寸；跨数据集比较时要统一坐标定义。第四，pointing 的监督比文本坐标更直接，但评测应看是否真的指向目标，而非只拟合亮度。第五，开放数据的成本在许可、标注一致性、清洗和评测复现；完全不用闭源模型生成数据并不自动保证质量。第六，pointing 能增强 VLM 的空间理解，但它不等于完整 grounding，也不能替代检测/分割任务。

## 7. 与本课机制实验的对应

`core.py` 的 `ImageEncoder`、`PointingNet(mode=...)`、`grid_to_coord`；`run.py` 的 `top_bright_centroid`、`grid_labels`、`eval_error` 分别实现伪目标、网格标签与坐标误差评估。`results.md` 报告 8 epoch 后的两条结果：reg 0.1205（3.86 像素）、grid 0.2024（6.48 像素），并强调目标是 pointing 接口与坐标监督，而非 Molmo 真实能力。可做的消融：把回归损失换成 L1、改变网格大小（8/16/32）、把目标换成更暗的像素集合、比较多任务（点+分类）；失败样例可记录目标本身不可从图像推断时误差接近随机。

## 8. 自测与论文阅读提示

回答 README 的六问：Molmo 的 pointing 与 grounding 坐标文本的区别；回归头与网格头的优缺点；网格大小如何影响误差；为何 CIFAR 伪点不能代表真实 pointing；PixMo 开放数据的价值；pointing 为何能增强空间理解。读 arXiv:2409.17146 时，先看 PixMo 的数据构建与“不依赖闭源模型”的动机，再看 Molmo 的视觉编码器、连接器与坐标 token 生成，接着看 pointing/counting/grounding 评测，最后看开放数据的许可与局限。结合本地 `code/molmo` 中 `olmo/model.py`、`image_vit.py` 与 `olmo/data` 的数据流程，思考迁移点：如果你的应用需要“指到某个区域”，应设计专用坐标 token，还是训练回归/网格头，并如何定义可信的评测目标？

## 原始论文

- **标题**：Molmo and PixMo: Open Weights and Open Data for State-of-the-Art Vision-Language Models
- **作者**：Matt Deitke 等（Ai2 / Allen Institute for AI）
- **发表**：CVPR 2025（2024）
- **arXiv**：[abs/2409.17146](https://arxiv.org/abs/2409.17146)
- **PDF**：[arxiv.org/pdf/2409.17146](https://arxiv.org/pdf/2409.17146)

## 官方资源

- [官方代码（allenai/molmo）](https://github.com/allenai/molmo)
- [官方权重（Molmo-7B-D-0924）](https://huggingface.co/allenai/Molmo-7B-D-0924)
- [官方项目页](https://molmo.allenai.org/)

## 学习仓库与补充资料

- [Molmo 官方仓库](https://github.com/allenai/molmo)
- [Molmo 项目页](https://molmo.allenai.org/)

## 读完要能回答

1. Molmo 与 PixMo 分别解决了“模型”与“数据”的什么问题？
2. pointing 输出是如何参数化的？和 grounding 的坐标文本有什么不同？
3. 完全开放的数据如何避免训练数据来自闭源模型？
4. Molmo 的视觉编码器和连接器设计是什么？
5. 开放数据在许可、清洗和评测上有什么额外成本？

## 机制实验（本地可跑）

实现 pointing head：在 CIFAR-10 图像上预测单个点坐标，用归一化坐标回归/网格分类做一个小实验，并评估坐标误差。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：63 · Cambrian-1](../63-cambrian-1/README.md)
