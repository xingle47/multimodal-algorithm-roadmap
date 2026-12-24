# 10 · SigLIP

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
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

SigLIP 把 CLIP 的 softmax/InfoNCE 换成逐对 sigmoid loss，避免全局归一化，使小 batch 训练和更稳定的图像-文本预训练成为可能。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

CLIP 的对比损失要在每个 batch 内对一整行做 softmax，这带来两个直接后果。其一，所有图像和文本共享同一个分母，必须知道整个 batch 的相似度才能归一化，难以把相似度矩阵切块计算，显存随负样本数增长。其二，损失对 batch 大小敏感：batch 小，每个样本拥有的负样本少，学到的区分能力弱；batch 大，内存和通信成本又高。

SigLIP 要回答的问题是：能否把“从一堆候选里选正确的一个”改成“判断每一对图文是否匹配”这样的逐对二分类？如果可行，softmax 的全局归一化就不存在了，每个图文对独立计算损失，可以分块累积，从而在小 batch 甚至分布式切分的条件下稳定训练。本课用同一套编码器、同一批数据对照两种损失，检查小 batch 行为差异。

## 2. 前置知识

- 对比学习：把匹配样本拉近、不匹配样本推远。
- 余弦相似度与 L2 归一化：$\hat{\mathbf{u}}=\mathbf{u}/\|\mathbf{u}\|$，点积 $\hat{\mathbf{u}}^\cdot\hat{\mathbf{v}}\in[-1,1]$。
- sigmoid 与 log-sigmoid：$\sigma(x)=1/(1+e^{-x})$，且 $\log\sigma(x)=-\log(1+e^{-x})$。
- 二分类与 BCE：真实标签 $y\in\{0,1\}$ 时损失为 $-[y\log p+(1-y)\log(1-p)]$；等价地可把 $y$ 写成 $\pm1$，用 $-\log\sigma(yx)$。
- 损失量纲：两个不同目标函数的数值不能直接比大小，只能比它们训练出的表示和评测指标。

## 3. 核心概念与公式

设图像嵌入 $\mathbf{u}_i$、文本嵌入 $\mathbf{v}_j$ 都是单位向量，相似度为 $S_{ij}=\mathbf{u}_i^\cdot\mathbf{v}_j$。SigLIP 给每个图文对构造一个 logit：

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

## 原始论文

- **标题**：Sigmoid Loss for Language Image Pre-Training
- **作者**：Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer
- **发表**：ICCV 2023 (Oral)（2023）
- **arXiv**：[abs/2303.15343](https://arxiv.org/abs/2303.15343)
- **PDF**：[arxiv.org/pdf/2303.15343](https://arxiv.org/pdf/2303.15343)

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

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：09 · CLIP](../09-clip/README.md) · [下一站：11 · 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck →](../11-multimodal-fusion/README.md)
