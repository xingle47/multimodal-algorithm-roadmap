# 12 · SigLIP

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**Sigmoid Loss for Language Image Pre-Training**

> **提示**：论文官方实现位于 JAX/Flax 的 big_vision；本课程本地代码使用高 star 的 PyTorch OpenCLIP 实现，便于和前面的 CLIP 直接对比。

## 先修

无

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [原始论文详解](paper/README.md)

## 为什么读它

SigLIP 把 CLIP 的 softmax/InfoNCE 换成逐对 sigmoid loss，避免全局归一化，使小 batch 训练和更稳定的图像-文本预训练成为可能。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

CLIP 的对比损失要在每个 batch 内对一整行做 softmax，这带来两个直接后果。其一，所有图像和文本共享同一个分母，必须知道整个 batch 的相似度才能归一化，难以把相似度矩阵切块计算，显存随负样本数增长。其二，损失对 batch 大小敏感：batch 小，每个样本拥有的负样本少，学到的区分能力弱；batch 大，内存和通信成本又高。

SigLIP 要回答的问题是：能否把“从一堆候选里选正确的一个”改成“判断每一对图文是否匹配”这样的逐对二分类？如果可行，softmax 的全局归一化就不存在了，每个图文对独立计算损失，可以分块累积，从而在小 batch 甚至分布式切分的条件下稳定训练。本课用同一套编码器、同一批数据对照两种损失，检查小 batch 行为差异。

## 2. 前置知识

- 对比学习：把匹配样本拉近、不匹配样本推远。
- 余弦相似度与 L2 归一化：$\hat{\mathbf{u}}=\mathbf{u}/\|\mathbf{u}\|$，点积 $\hat{\mathbf{u}}\cdot\hat{\mathbf{v}}\in[-1,1]$。
- sigmoid 与 log-sigmoid：$\sigma(x)=1/(1+e^{-x})$，且 $\log\sigma(x)=-\log(1+e^{-x})$。
- 二分类与 BCE：真实标签 $y\in\{0,1\}$ 时损失为 $-[y\log p+(1-y)\log(1-p)]$；等价地可把 $y$ 写成 $\pm1$，用 $-\log\sigma(yx)$。
- 损失量纲：两个不同目标函数的数值不能直接比大小，只能比它们训练出的表示和评测指标。

## 3. 核心概念与公式

设图像嵌入 $\mathbf{u}_i$、文本嵌入 $\mathbf{v}_j$ 都是单位向量，相似度为 $S_{ij}=\mathbf{u}_i\cdot\mathbf{v}_j$。SigLIP 给每个图文对构造一个 logit：

$$
\ell_{ij}=t\,S_{ij}+b
$$

这里 $t=\exp(\text{logit\_scale})$ 是可学习尺度，$b=\text{logit\_bias}$ 是可学习偏置。标签矩阵定义为

$$
Y_{ij}=+1 \text{（对角线，匹配）},\qquad Y_{ij}=-1 \text{（其余位置，不匹配）}
$$

损失是对 $B\times B$ 个位置独立二分类的平均：

$$
\mathcal{L}_{\text{sig}}=-\frac{1}{B^2}\sum_{i=1}^{B}\sum_{j=1}^{B}\log\sigma\!\left(Y_{ij}\,\ell_{ij}\right)
$$

对照 CLIP 的 InfoNCE：它先对所有 $j$ 做 softmax 再取正确类别的对数概率，分母里包含一整行的其他样本，因此位置之间耦合；SigLIP 没有分母，各项独立。写成一个矩形式对比就是：CLIP 用“行内竞争”，SigLIP 用“逐对判别”。

为什么需要可学习的 bias $b$？一个 batch 中正样本只占 $1/B$，绝大多数是负样本。当相似度较小、没有 bias 时，模型很容易把所有 logit 都压成负数，从此收不到让正样本变大的有效梯度，或收敛很慢。$b$ 把决策边界整体平移，让模型自己学习正负样本的先验比例。如果去掉它，正负样本不均衡会让训练更难平衡，尤其在小 batch 上；这一步在本课 `SigmoidLoss` 中实现为 `logit_bias`，初始化为 `-10.0`，与 `logit_scale = log(10.0)` 一起作为可学习参数。

## 4. 模型结构 / 算法流程与数据流

两种损失共享同一套双塔编码器，这样模型容量完全一致：

```text
图像 (B,3,32,32) → ImageEncoder → (B,64) → L2 normalize → U
文本 (B,L)       → TextEncoder  → (B,64) → L2 normalize → V
S = U @ Vᵀ → (B,B)
SigLIP: logits = exp(scale) * S + bias；labels = ±1；mean(-log sigmoid(labels*logits))
CLIP:   logits = exp(scale) * S；对称 cross_entropy，标签为对角线
```

在 `impl/core.py` 里，`MiniCLIP` 的 `forward` 直接返回两个 `(B,D)` 的归一化嵌入，损失类单独接收这两个矩阵。`SigmoidLoss` 用 `torch.eye(B)` 生成单位阵再乘 2 减 1，得到 $\pm1$ 标签；`SoftmaxLoss` 则计算两个方向的交叉熵再取平均。数据流的关键区别只在最后一步：一个逐元素算 `logsigmoid`，一个按行归一化。

## 5. 训练目标与推理流程

训练方面，本课让 `sigmoid` 与 `softmax` 在 batch=4 和 batch=10 两组设置下各跑 500 步；每步从当前 batch 类别中每类抽 1 张图。优化后共同评估两种任务：i2t 是每张测试图在 10 个类别 prompt 里检索正确类别的 R@1；t2i 是每个文本 prompt 在 512 张测试图里找最近图、检查类别是否匹配。这个评测不再训练分类头，能直接反映表示是否对齐。

实测结果（数据、模型和训练步数完全一致）：

| 损失 | batch | i2t R@1 | t2i R@1 |
|---|---:|---:|---:|
| sigmoid | 4 | 0.2910 | 0.4000 |
| sigmoid | 10 | 0.3516 | 0.4000 |
| softmax | 4 | 0.2266 | 0.4000 |
| softmax | 10 | 0.3633 | 0.7000 |

初始 i2t 均为 0.0957，接近 10 类随机水平。可以看到两点：batch=4 时 sigmoid 的 i2t 高于 softmax；batch=10 时 softmax 反超。t2i 的差异则受候选图像数量影响更大。

需要说明的是，这里的样本很小、模型很小、步数很短，结果只能说明“损失形式与 batch 大小存在交互”，不能当作 SigLIP 论文大规模结论的复现。注意表格中 final loss 的绝对值也不应跨损失比较，因为 sigmoid 损失和交叉熵的定义不同。

## 6. 关键设计取舍与常见误区

第一，“sigmoid loss 没有负样本”是常见误解。它同样使用批次中其他图文对作为负样本，只是这些负样本不进入 softmax 分母，而是各自贡献一个二分类项。它避免了全局归一化，但没有消除对负样本的需求。

第二，sigmoid loss 的真正工程优势是可切块。因为每个位置独立，可以把大矩阵分成多块计算并求和，不必同时保存整行 softmax 结果，显存和通信可按块控制。它使小 batch 训练也不至于完全失效，并在分布式训练时更灵活。代价是损失没有 softmax 那样显式的相对竞争结构，需要 batch 足够多样。

第三，$t$ 与 $b$ 分工不同：前者调节相似度曲线的陡峭程度，后者调节正负概率的先验不全等。两者都做梯度学习；初始化不当会让训练早期缺少有效梯度。

第四，选择哪种损失要结合场景。当任务需要跨模态检索排序、希望相似度在候选集内做相对比较时，softmax/InfoNCE 仍是自然选择；当训练受显存限制、需要大 batch 分块或在线负样本流式处理时，sigmoid 更省资源。论文也指出 sigmoid 在正负恒等和稳定性上有好处，而实践中两者差距常取决于数据与训练预算，不能简单说哪一种永远更好。

## 7. 与本课机制实验的对应

`impl/core.py` 的结构与上面的公式一一对应：`ImageEncoder` 用卷积把 32×32 降到 8×8 再全局池化到 `(B,d_model)`；`TextEncoder` 用字符 embedding、masked mean 和两层 MLP；`MiniCLIP` 提供 `encode_image`、`encode_text`，两者都做 L2 归一化。

两个损失类各自控制关键参数：`SigmoidLoss` 有 `logit_scale` 和 `logit_bias`，前向中用 `torch.eye(B)` 构造 $\pm1$ 标签并返回 `-F.logsigmoid(labels * logits).mean()`；`SoftmaxLoss` 只有 `logit_scale`，返回 `0.5 * (CE(logits, labels) + CE(logits.T, labels))`。实验脚本让两个损失共享编码器、共享数据流，改变 batch=4/10，正是本课“比较两种 loss 与 batch 敏感性”的机制点。你可以在 `run.py` 中进一步改 `logit_bias` 是否固定、或改成更大的 batch 再做消融，但要注意报告结果时区分损失自身数值和评测 R@1。

## 8. 自测与论文阅读提示

用本课问题自测：CLIP 的 softmax 对比损失为何受 batch size 影响；sigmoid loss 的 bias 为什么存在、去掉会怎样；逐对二分类为何能处理非对角负样本；SigLIP 与 CLIP 在表示质量、训练稳定性和工程成本上如何比较；什么情况下仍应选择 softmax/InfoNCE。再想一层：为什么小 batch 下 softmax 的负样本不够？如果把文本编码器换成 Transformer，形状和效果会怎样变化？

读论文时抓住三条主线：一是 InfoNCE 到 sigmoid 的推导和 $\pm1$ 标签写法；二是 bias 的消融与初始化方式；三是作者关于 batch size、分块计算和训练稳定性的实验。读到与训练资源相关的结论时留意其规模条件，把结论理解为“在论文设定下成立”，而不是无条件外推。最后，把论文的机制与本课 CIFAR 小实验对照，明确哪些现象已经复现、哪些需要更大规模才能验证。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Sigmoid Loss for Language Image Pre-Training
- 作者：Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer
- 发表：ICCV 2023 (Oral)（2023）
- arXiv：<https://arxiv.org/abs/2303.15343>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

CLIP 式的图文预训练把一批图像和文本编码成单位向量，在相似度矩阵的每一行和每一列上做 softmax，再把正确配对当成分类标签。这个目标很有效，但它要求一次看到整行或整列的相似度才能归一化，带来两个直接后果。第一，损失与 batch 强耦合：batch 太小，每个样本可对比的负样本少，表示学得不够 discriminative；batch 太大，显存和通信成本又迅速上升。第二，softmax 的全局归一化让相似度矩阵难以任意切块，无法在不知道整行结果时先算一部分损失，限制了分布式训练和显存优化。

SigLIP 要回答的是：能否把“从一堆候选里选出正确的一个”改写成“逐对判断这段文字与这张图是否匹配”？如果每个图文对独立计算一个二分类损失，就不存在必须对整行归一化的分母，损失可以按块累加；这样或许能解除 batch 大小与损失形式的绑定，在小 batch 下也保持有效，并且把 batch 推到更大规模。论文同时研究一个工程上常被忽略的细节：正样本只占相似度矩阵的 $1/B$，如何用可学习的偏置让训练从正确的先验出发。

### 2. 核心贡献

第一，提出 pairwise sigmoid loss。它把每个图文对的匹配与否当成一个二分类问题，用 sigmoid 和 logistic 损失逐元素计算；正样本标签为 $+1$，其余为 $-1$。因为不需要对整行 softmax，损失可分解为多个块的和，既支持分块计算，也让显存主要随块大小而不是完整 $B \times B$ 矩阵增长。

第二，引入两个可学习标量：控制相似度陡峭程度的温度与平移决策边界的偏置。作者发现偏置对训练稳定性尤其重要，并给出了合适的初始化。论文还系统比较了 sigmoid 与 softmax 在不同 batch 下的表现，指出 sigmoid 在较小 batch 下更好，同时能把 batch 继续放大；当 batch 达到百万级时收益递减，约 32k 已足够，不需要盲目堆 batch。

第三，把损失改进与 Locked-image Tuning（LiT）结合，用冻结图像塔、训练文本塔的设置得到 SigLiT 模型：仅用 4 个 TPUv4 芯片、训练 2 天，就在 ImageNet 上达到 84.5% 的零样本准确率。这个结果强调，损失函数和训练效率的改进不只是理论优雅，也能在有限算力下得到有竞争力的零样本模型。

第四，利用 sigmoid 损失把 batch 大小解耦的特点，进一步研究“图像数量”“图文对数量”和负正样本比例等变量，说明扩大 batch 的收益从哪里来、何时饱和。论文还发布了 SigLIP 系列模型与代码，成为后续多模态模型和大规模视觉预训练的重要基础。

### 3. 方法与结构

设图像编码器输出 $\mathbf{u}_i$，文本编码器输出 $\mathbf{v}_j$，两者都做 $L_2$ 归一化，图文相似度为

$$
S_{ij}=\mathbf{u}_i^\top \mathbf{v}_j
$$

SigLIP 不构造 softmax 分母，而是为每个位置计算一个 logit：

$$
z_{ij}=t\,S_{ij}+b
$$

其中 $t$ 是可学习尺度，通常用 $\exp(\cdot)$ 参数化以保证为正；$b$ 是可学习偏置。标签定义为

$$
y_{ij}=+1 \quad \text{若 } i=j,\qquad
y_{ij}=-1 \quad \text{若 } i\ne j
$$

损失是对所有 $B^2$ 个位置的平均 logistic 损失：

$$
\mathcal{L}_{\text{sig}}=-\frac{1}{B^2}\sum_{i=1}^{B}\sum_{j=1}^{B}
\log\sigma\!\left(y_{ij} z_{ij}\right)
$$

这里 $\sigma(x)=1/(1+e^{-x})$。把 $y_{ij}=\pm1$ 代入后，正样本项鼓励 $z_{ii}$ 变大，负样本项鼓励 $z_{ij}$ 变小；每个位置独立，因此不必在图中有任何“行归一化”。与 CLIP 的 InfoNCE 对比可以看得更清楚：

$$
\mathcal{L}_{\text{softmax}}=-\frac{1}{B}\sum_{i=1}^{B}
\log\frac{\exp(t S_{ii})}{\sum_{j=1}^{B}\exp(t S_{ij})}
$$

softmax 的每个位置都出现在分母里，位置之间存在竞争；sigmoid 则把同一条对角线的正样本和所有非对角位置都当成独立的二分类样本。两者都使用 batch 内的其他图文对作为负样本，区别在于是否对负样本做全局归一化。

偏置 $b$ 并非可有可无。没有偏置时，若所有 logit 都接近零，正样本和负样本的梯度会互相抵消，模型容易停在“所有配对的概率都为 $1/2$”的平坦区域。更具体地说，batch 中正样本只有 $B$ 个，而非对角负样本有 $B(B-1)$ 个；如果直接让初始 logit 接近零，模型很难在早期同时把正样本推高、把海量负样本压低。$b$ 让决策边界整体平移，相当于学习正负先验，论文将其初始化为 $-10$，把尺度初始化为对应约 10 的值，从而在训练一开始就给出合理的正负概率。该初始化对收敛速度和最终表现都有影响。

从实现角度看，sigmoid 损失的另一个关键点是分块。由于损失是 $B^2$ 项的求和，训练系统可以把相似度矩阵划成若干块，逐块计算 logits 和损失，再累加梯度或统计量；不需要同时保留完整 softmax 归一化所需的中间量。注意 block 切分仍然需要处理同一批样本之间的配对，块与块之间不能泄漏标签，但计算图更灵活，显存峰值也更可控。这种形式非常适合大 batch 或分布式数据并行。

### 4. 数据、训练与实验设置

论文在大规模网页图文对上进行预训练，使用可扩展的图像编码器和文本编码器。为了控制实验变量，SigLIP 与 softmax 基线共享编码器结构和数据流，只改变最后的损失函数；同时考察不同模型规模、不同 batch 大小以及是否使用 LiT（冻结图像编码器，只训练文本编码器）等设置。

训练使用标准的对比学习数据管线：每张图像对应一段或多段文本，经过图像塔和文本塔得到嵌入，再做归一化与相似度计算。论文把 batch 从常规的数千、数万一直推到百万级，观察性能如何随 batch 变化；同时比较 sigmoid 与 softmax 在相同 batch 下的差异，以及两者在各自最优 batch 附近的峰值。由于 sigmoid 不依赖全局分母，作者还可以独立调整每个训练批次中的图像数和文本对数，分析“更多图像”与“更多图文对”哪一个对性能贡献更大，以及负样本数量相对于正样本数量是否存在最优区间。

评测主要包括零样本图像分类和图文检索。零样本分类沿用 CLIP 的协议：把类别名放进文本提示，编码成文本原型，图像特征与原型做相似度后取最大；检索则在候选图库或文本库中按相似度排序，报告前若干位的命中率。论文还报告了不同模型规模下的结果，并比较 SigLIP 与同规模 softmax 模型的训练效率和最终精度。需要说明的是，sigmoid 损失和 softmax 损失定义不同，它们的损失绝对值不能直接比较，只能在同一评测协议下比较学到的表示。

### 5. 主要结果与证据

最直接的结果是 SigLiT 的效率收益：仅用 4 个 TPUv4、训练 2 天，就在 ImageNet 零样本分类上达到 84.5% 的准确率。这个数字由 SigLIP 论文报告，不能和 CLIP 的 76.2% 简单横比，因为模型规模、训练数据和评估设置都不同；但它确实说明 sigmoid 损失配合冻结图像塔，可以在有限算力下得到很强的零样本分类器。

batch 大小方面，论文的关键结论有三点。其一，sigmoid 损失在较小 batch 下优于 softmax，缓解了“batch 不够大就学不好”的问题。其二，sigmoid 允许继续把 batch 推到数万以上，甚至到百万级，但收益递减；32k 左右的 batch 已经足够，继续放大带来的增益有限，计算资源未必划算。其三，两种损失在大 batch 下都能工作，softmax 并未在性能上被彻底淘汰，选择取决于训练预算、显存条件和数据规模。

偏置与初始化是论文反复强调的消融对象。作者比较了有偏置、无偏置以及不同初始化方式，发现没有偏置或初始化不当时，模型需要更长时间才能脱离“所有 logit 接近零”的区域，尤其在小 batch 下更明显；合适的偏置能让正负样本的决策边界从训练早期就合理。分块计算则展示了工程价值：在不改变数学目标的前提下降低显存、提高硬件利用率，使大 batch 训练更可行。

此外，论文通过“图像数、图文对数、负正比例”的受控实验说明，batch 增大带来的收益有一部分来自更多独立负样本，有一部分来自更多样化的图像或文本。作者同时指出，扩大 batch 到百万级后边际收益迅速衰减，这为后来者选择 32k 左右的训练配置提供了依据。SigLIP 系列模型的发布也让社区能够把 sigmoid 损失直接用于下游多模态模型。

### 6. 局限与影响

sigmoid 损失并非“没有负样本”或“无需 batch”。它依然把同批次的非对角图文对当作负样本，只是不再通过 softmax 分母做全局竞争；因此数据多样性、负样本数量和正负比例仍然影响学习。与 softmax 相比，逐对二分类不直接优化“在所有候选里正确项排第一”的相对排序目标，对于检索这类需要候选集内比较的任务，softmax/InfoNCE 仍可能更自然。论文也没有声称 sigmoid 在所有数据规模和模型规模下都严格优于 softmax，其实验结论更接近“在论文的设定下各有优势，且 sigmoid 对小 batch 和可分块更友好”。

另一个限制是偏置与温度的初始化、数值范围和训练调度需要调好。虽然论文给出了稳健的默认设置，但不同数据分布、不同编码器规模下，最佳尺度与偏置可能不同。sigmoid 损失的绝对值也不能和交叉熵直接比较，分析时必须统一到评测指标。此外，论文主要研究的是分类和检索，没有展开生成式任务；sigmoid 损失本身也不提供语言生成能力。

影响方面，SigLIP 提供了一种比 CLIP 更易扩展的图文预训练目标，成为后续视觉语言模型（如 SigLIP 系列、PaliGemma 等）常用的视觉塔训练方式。它关于 batch 大小、偏置和分块计算的结论，被大量工程实践采纳：当显存受限或需要分布式切分时，逐对 sigmoid 往往是比全局 softmax 更实际的选择。同时，论文把“损失函数、batch 与数据组成”放在一起做受控研究，提醒后来的读者不要只比较模型结构，还要关注训练目标的归一化方式和数据配比。

### 7. 阅读路线与思考题

建议先读摘要与损失定义，明确 sigmoid 与 softmax 的唯一结构性差别；再读第 3 节关于偏置的动机和初始化，理解为什么正负样本不均衡会让零初始化的 logit 难以训练；然后看 batch 大小实验与“examples vs pairs”分析，最后看 LiT 设置和 SigLiT 的效率结果。附录中的伪代码和不同规模模型结果，适合在理解主线后对照阅读。

思考题：为什么 softmax 的全局归一化会限制分块计算，而 sigmoid 可以按块累加？sigmoid 损失为什么仍需要负样本，和“没有负样本”的说法差别在哪里？偏置 $b$ 和温度 $t$ 各自调节什么，若去掉 $b$ 或把它初始化得过大/过小会发生什么？为什么 batch 从 32k 增加到 1M 的收益会递减？在什么任务上 softmax 的候选集竞争结构仍然不可替代？如果要把 SigLIP 用作多模态大模型的视觉塔，你会如何选择 batch、初始化以及是否冻结图像塔？把这些问题与 CLIP 的 InfoNCE 和本课的小规模对照实验放在一起，有助于区分“数学形式的差异”和“实际训练中的效率差异”。

## 官方资源

- [官方代码（big_vision，JAX/Flax）](https://github.com/google-research/big_vision)
- [技术文档（Hugging Face SigLIP）](https://huggingface.co/docs/transformers/model_doc/siglip)
- [官方模型（SigLIP base patch16-224）](https://huggingface.co/google/siglip-base-patch16-224)

## 学习仓库与补充资料

- [OpenCLIP（PyTorch 实现，支持 SigLIP）](https://github.com/mlfoundations/open_clip)
- [Transformer 文档：SigLIP](https://huggingface.co/docs/transformers/model_doc/siglip)

## 读完要能回答

1. 为什么 CLIP 的 softmax 对比损失会受到 batch size 影响？
2. sigmoid loss 的 bias 参数为什么存在？去掉会怎样？
3. 逐对二分类损失为什么能处理非对角负样本？
4. SigLIP 与 CLIP 的表示质量、训练稳定性和工程成本如何比较？
5. 什么情况下仍然应该选择 softmax/InfoNCE？

## 机制实验（本地可跑）

在 CIFAR-10 图文对上实现 sigmoid pairwise loss 和 CLIP softmax loss，固定相同的小模型和 batch，比较两种 loss 的收敛、batch 敏感性和检索 R@1。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：11 · CLIP](../11-clip/README.md) · [下一站：13 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck →](../13-multimodal-fusion/README.md)
