# 52 · InternVL3

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models**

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

InternVL3 重点在“原生多模态预训练”和训练/测试配方，适合研究如何把图文混合训练流程做得更干净。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

InternVL3 把重点放在“原生多模态预训练”和训练/测试配方。一个核心工程问题是：不同分辨率的图像会产生不同数量的 patch token；若位置编码依赖固定长度的可学习位置表，模型就很难在多种网格尺寸间复用。V2PE（Variable Visual Position Encoding）讨论的是让位置编码适应可变位置间隔。本课用一个简化的归一化连续 2D 正弦位置编码，让同一个模型同时处理 $32\times32$（$8\times8=64$ 个 patch token）和 $16\times16$（$4\times4=16$ 个）输入。

读完要能回答：native multimodal pretraining 与“先训 LLM 再接入视觉”有何差别；V2PE 有什么作用；图文混合训练如何处理不同任务的 loss 与模板；test-time scaling 对结果的影响；InternVL3 与 2.5 最关键的变化。本课只实现 V2PE 这一项，不实现混合训练、MPO、test-time scaling。

## 2. 前置知识

ViT 的 patch embedding、序列长度与分辨率的关系；Transformer encoder 的自注意力、FFN、LayerNorm、pre-norm；正弦位置编码；归一化坐标；图像插值；PyTorch 的 $(B,N,D)$ 形状；复杂度 $\mathcal{O}(N^2D)$。先明确：patch token 数 $N=(H/p)\cdot(W/p)$，$p$ 是 patch 边长；若 $p=4$，$32\times32$ 得 $8\times8=64$，$16\times16$ 得 $4\times4=16$。图像像素多四倍，token 多四倍，而注意力计算量约多十六倍。

## 3. 核心概念与公式

PatchEmbed 用 $\mathrm{Conv2d}(3,D,\mathrm{kernel}=4,\mathrm{stride}=4)$，无 padding，输出 $(B,D,H/4,W/4)$，flatten+transpose 得 $(B,N,D)$。固定位置表 $\mathrm{nn.Embedding}(M,D)$ 需要预先指定最大长度 $M$；多分辨率时 $N$ 变化，要么插值位置表，要么换位置编码。

本课 V2PE 的具体做法：对 $H_p\times W_p$ 网格生成归一化行列坐标 $y_i=i/(H_p-1)$、$x_j=j/(W_p-1)$，范围 $[0,1]$（$H_p=1$ 时取 $0$；代码直接用 linspace，故此处讨论常规 $H_p>1$）。设 $d$ 为隐藏维，$d$ 需被 4 整除：每个轴占 $\mathrm{half}=d/2$ 维，每个轴用 $\mathrm{half}/2$ 组频率。频率 $\omega_k=10000^{-2k/\mathrm{half}}$，$k=0,1,\dots,\mathrm{half}/2-1$（代码以 arange(0,half,2) 生成）。编码为：$y$ 轴每个频率放一对 $[\sin(y_i\cdot\omega_k\cdot s),\cos(y_i\cdot\omega_k\cdot s)]$，$x$ 轴同理；最后把 $y_{\text{pe}}$ 与 $x_{\text{pe}}$ 拼接得 $(1,N,D)$。$s$ 是标量可学习参数 $\mathrm{pos\_scale}$，初值 1，用来学习位置间隔的缩放。

为什么不固定位置表就能适配？正弦编码是位置的函数，$N$ 变化时按新网格在线计算即可，不需要改变参数。为什么叫“variable interval”？归一化后所有分辨率都落在 $[0,1]$，但相邻 token 的坐标间隔是 $1/(H_p-1)$ 或 $1/(W_p-1)$，随分辨率变化；同一模型因此看到不同的实际间隔。官方 V2PE 在 LLM 的位置编码层使用可变位置间隔；本课在视觉编码器入口用简化 2D 正弦实现类比，不能等同。

## 4. 模型结构 / 算法流程与数据流

MiniInternVL3：$\mathrm{PatchEmbed}(4\times4,\mathrm{stride}=4)$ $\to$ 加位置编码 $\to$ 2 个 $\mathrm{TransformerEncoderLayer}(\mathrm{d\_model}=64,\mathrm{nhead}=4,\mathrm{dim\_feedforward}=128,\mathrm{dropout}=0.1,\mathrm{GELU},\mathrm{norm\_first}=\mathrm{True})$ $\to$ 对 token 求平均 $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(64,10)$。输入 $32\times32$ 时 token 为 $(B,64,64)$，输入 $16\times16$ 时为 $(B,16,64)$；位置编码分别为 $(1,64,64)$ 与 $(1,16,64)$，相加时广播到 batch。Transformer 的 $q/k/v$ 形状都是 $(B,N,64)$，注意力矩阵是 $(B,4,N,N)$；$N$ 越大，空间与计算越大。

`core.py` 的 Variable2DPosition 在 forward 中从 $H,W$ 动态计算位置，$\mathrm{pos\_scale}$ 作为参数参与梯度；PatchEmbed 不依赖固定分辨率。`run.py` 将 $32\times32$ 标准化图像用双线性插值下采样到 $16\times16$，得到 train16/test16；每个 epoch 依次在 train32 和 train16 上训练，然后在两个测试集上分别评估，因此同一套参数同时学习两个分辨率。

## 5. 训练目标与推理流程

本课是分类：两个分辨率都用交叉熵损失，标签共享。训练 10 个 epoch，AdamW，lr=2e-3，weight_decay=1e-4，batch=64，图像先按训练集统计量标准化，$16\times16$ 由 $32\times32$ 插值得到。模型共 70,859 参数。结果（本地 results.md）：acc32=0.4004，acc16=0.3828；最终 test_loss32=1.6510、test_loss16=1.7088，耗时 18.44s。

推理时给定任意 $H\times W$ 图像，先算 $H_p=H/4$、$W_p=W/4$，生成对应位置编码后前向即可；例如 $64\times64$ 图像会有 $16\times16=256$ 个 token（本课模型未训练该分辨率，只能说明形状可生成）。真实 InternVL3 的训练还会混合图文数据、不同任务模板与 loss 权重，并做 test-time scaling；其原生多模态预训练是把图像与文本在同一预训练流程中联合建模，而不是等 LLM 训完再嫁接视觉，这样做能让视觉表示更早进入语言建模目标，但对数据配比、训练稳定性与算力提出了更高要求。

## 6. 关键设计取舍与常见误区

第一，固定长度位置表不是不能用，而是需要插值或截断、并且要和 $N$ 绑定；正弦/连续坐标更容易扩展到新分辨率，但归一化会压缩区别：同一坐标范围下，高分辨率相邻 token 的间隔更小，模型仍需从数据中学习这种尺度变化。可学习的 $\mathrm{pos\_scale}$ 就是给模型一个调节旋钮。

第二，V2PE 不是“不要位置编码”。注意力对顺序不敏感，去掉位置编码会丢失空间结构；V2PE 改变的是位置的表示方式和间隔，而不是取消位置信息。把本课的视觉侧简化实现说成论文完整机制，是常见夸大。

第三，native multimodal pretraining 不只是“把视觉编码器和 LLM 一起训练”这么简单；它涉及数据混合比例、任务模板、训练阶段与目标设计。本课不实现这些，不能用它判断原生预训练与后接视觉的优劣。

第四，test-time scaling 并不改变模型参数，而是推理阶段增加采样/验证等计算；它会提升某些可验证任务的表现，但也增加延迟，且不能替代训练数据与模型能力。

第五，高分辨率不是免费的：分辨率翻倍，token 数按平方增长，注意力的计算和显存也随之增长；V2PE 只解决位置编码的适配，不解决成本。

## 7. 与本课机制实验的对应

函数对应：PatchEmbed 把图像切成 token；Variable2DPosition 根据网格 $H,W$ 生成归一化 2D 正弦位置并用 $\mathrm{pos\_scale}$ 缩放；MiniInternVL3.forward 计算网格尺寸、加位置、过 Transformer、平均池化、分类。`run.py` 的 train_epoch/evaluate 计算 loss/准确率，main 构造 train32/train16 与对应测试集，共用一个模型。

结果（本地 results.md）：params=70,859；acc32=0.4004、acc16=0.3828；最终 loss32=1.6510、loss16=1.7088。可做消融：把 Variable2DPosition 换成固定 nn.Embedding，检查 $16\times16$ 输入是否会因位置表/长度处理失效；去掉 $\mathrm{pos\_scale}$ 或固定为 1；加入 $64\times64$ 输入观察 token 数与显存；比较只训练单一分辨率与混合训练的差异。

## 8. 自测与论文阅读提示

自测：1）为什么固定长度位置表不适合多分辨率？2）归一化坐标如何改变位置间隔？3）正弦位置编码为什么可以处理任意长度？4）V2PE 在 LLM 侧与视觉侧可能有什么区别？5）$64\times64$ 输入会生成多少 token？6）原生多模态预训练与后训练阶段再接视觉有什么不同？

阅读论文时先看摘要与引言，明确 native multimodal pretraining、V2PE、混合训练与 test-time scaling 四块；再读 V2PE 的动机、公式与位置分配，注意位置编码是在 LLM 的哪个层、如何区分视觉与文本 token；最后看数据/训练配方与评测。论文的具体数值请核对原文，本课只做机制对照。论文页面：https://arxiv.org/abs/2504.10479

## 原始论文

- **标题**：InternVL3: Exploring Advanced Training and Test-Time Recipes for Open-Source Multimodal Models
- **作者**：Jinguo Zhu, Weiyun Wang 等（InternVL Team）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2504.10479](https://arxiv.org/abs/2504.10479)
- **PDF**：[arxiv.org/pdf/2504.10479](https://arxiv.org/pdf/2504.10479)

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL3-8B）](https://huggingface.co/OpenGVLab/InternVL3-8B)

## 学习仓库与补充资料

- [InternVL 官方 README 与训练说明](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. native multimodal pretraining 与先训练 LLM 再接入视觉有什么差别？
2. V2PE（Variable Visual Position Encoding）有什么作用？
3. 图文混合训练如何处理不同任务的 loss 和模板？
4. test-time scaling 对结果有什么影响？
5. InternVL3 与 InternVL2.5 最关键的变化是什么？

## 机制实验（本地可跑）

本地运行 InternVL3-8B，对比 InternVL2.5-8B 在 OCR、图表、多图任务上的输出；尝试用官方 prompt 模板复现一组评测结果。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：51 · InternVL 2.5](../51-internvl-2.5/README.md) · [下一站：53 · InternVL 3.5 →](../53-internvl-3.5/README.md)
