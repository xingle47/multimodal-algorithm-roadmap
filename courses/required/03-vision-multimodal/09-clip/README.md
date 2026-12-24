# 09 · CLIP

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**Learning Transferable Visual Models From Natural Language Supervision**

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

CLIP 确立了图像-文本对比学习范式，是零样本分类、跨模态检索和 VLM 视觉-语言对齐的基础。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

传统图像分类要先定义好一套类别，再收集带标签的数据训练专门的分类头。这样得到的模型很难迁移到训练时没见过的类别。CLIP 换了一个思路：把“这张图是什么”变成“这张图与哪句自然语言描述更匹配”，直接从海量“图像-描述”对中学习一个图像和文本共享的向量空间。

核心代码答案是对比学习。训练时，一个 batch 内第 i 张图的正确文本就是第 i 句，配对样本余弦相似度要高，其余组合要低。训练后，新类别的名字就能直接当文本查询使用：不需要新标签、不需要再训练，只要把类别名写成 prompt，就能做零样本分类、跨模态检索。本课要讲清的是这个范式怎么定义目标函数、怎么计算，以及它的边界在哪里。

## 2. 前置知识

读这课前，先补齐下面几件事。

- 向量与点积：两个向量 $\mathbf{a},\mathbf{b}$ 的点积 $\mathbf{a}^\cdot\mathbf{b}=\sum_k a_k b_k$，衡量方向上的接近程度。张量乘法写成 $U V^\top$，其中 $U\in\mathbb{R}^{B\times D}$、$V\in\mathbb{R}^{B\times D}$，结果为 $B\times B$ 的矩阵。
- L2 归一化：$\hat{\mathbf{u}}=\mathbf{u}/\|\mathbf{u}\|$。归一化后点积等于余弦相似度，取值范围固定在 $[-1,1]$。
- softmax：把一行实数 $z_1,\dots,z_B$ 变成概率 $\mathrm{softmax}(z)_i=e^{z_i}/\sum_j e^{z_j}$。
- 交叉熵：给概率 $p$ 和真实类别 $y$，损失为 $-\log p_y$。分类任务中只需对正确类别的概率取负对数。
- batch 与张量维度：$B$ 是批大小，$D$ 是嵌入维度，$L$ 是文本长度。

## 3. 核心概念与公式

设图像编码器为 $f$、文本编码器为 $g$。对一个 batch 的 $B$ 对图文：

$$
\mathbf{u}_i=\frac{f(I_i)}{\|f(I_i)\|},\qquad
\mathbf{v}_i=\frac{g(T_i)}{\|g(T_i)\|},\qquad i=1,\dots,B
$$

两者都是 $D$ 维单位向量。相似度矩阵为 $S=UV^\top\in\mathbb{R}^{B\times B}$，$S_{ij}=\mathbf{u}_i^\cdot\mathbf{v}_j$。引入可学习的尺度 $t$（代码里写作 `scale = exp(logit_scale)`），logits 为

$$
\ell_{ij}=t\,S_{ij}
$$

图像到文本方向的损失是每一行做 $B$ 类分类：

$$
\mathcal{L}_{i2t}=-\frac1B\sum_{i=1}^{B}\log\frac{\exp(\ell_{ii})}{\sum_{j=1}^{B}\exp(\ell_{ij})}
$$

文本到图像方向对列做同样的分类：

$$
\mathcal{L}_{t2i}=-\frac1B\sum_{i=1}^{B}\log\frac{\exp(\ell_{ii})}{\sum_{j=1}^{B}\exp(\ell_{ji})}
$$

总损失取平均：$\mathcal{L}=(\mathcal{L}_{i2t}+\mathcal{L}_{t2i})/2$。

为什么需要对称损失？第一项里文本只是被查询的候选，第二项里图像才是候选。两者分开计算，才能同时要求“每张图能找到自己的文本”和“每段文本能找到自己的图”，两个编码器都被双向监督。温度 $t$ 控制 softmax 的尖锐程度：$t$ 太小所有位置概率接近均匀、梯度弱；$t$ 太大则很小差异也会把概率压到极端，训练不稳定。CLIP 把 $t$ 作为可学习参数，初始值对应温度约 0.07，即 `logit_scale = log(1/0.07)`。

## 4. 模型结构 / 算法流程与数据流

CLIP 是双塔结构，两条分支各自编码，只在最后的相似度计算处相遇：

```text
图像 (B,3,H,W) → ImageEncoder → (B,D) → L2 normalize → U (B,D)
文本 (B,L)     → TextEncoder  → (B,D) → L2 normalize → V (B,D)
S = U @ Vᵀ → (B,B) → 乘温度 → 对角线为正样本 → 对称交叉熵
```

本课的 `MiniCLIP` 把图像塔写成三层卷积加全局平均池化，文本塔写成字符 embedding 的 masked mean 再加两层 MLP，两边输出都通过 `encode_image` / `encode_text` 做 `F.normalize(..., dim=-1)`。真正的 CLIP 语言侧是 Transformer，但张量流完全一样。

零样本分类的数据流是：把 $C$ 个类别名套进模板，得到 $C$ 条文本，编码成 $V\in\mathbb{R}^{C\times D}$；测试图像编码成 $U\in\mathbb{R}^{N\times D}$；计算 $U V^\top\in\mathbb{R}^{N\times C}$；每行取 argmax。整个过程不更新任何参数，所以叫“零样本”。检索任务则反过来：给定图像，在文本库中按相似度排序，用 R@1 衡量第一条是否命中。

## 5. 训练目标与推理流程

训练时最关键的是 batch 的构造。如果 batch 里出现两张图属于同一个类别、文本却一模一样，那么对第 i 张图来说，第 j 张图配的同类文本并不是错误答案，却被标准对角线标签当成负样本，这就是“假负样本”。本课实验每步从每个类别随机抽一张图，共 10 类，正好保证一个 batch 内文本一一对应，于是标签就是对角线 `arange(B)`。原论文用很大的 batch 以增大负样本数量，但同样关注重复文本带来的噪声。

训练目标是上一节的对称交叉熵。优化器在本地实验里用 AdamW，学习率 `3e-3`，训练 600 步，batch=10。推理时模型参数固定，计算文本特征后做矩阵乘，按 argmax 分类；检索任务则对相似度排序并计算 R@1。训练与推理的差别在于：训练要让“正确对高分、错误对低分”，推理只关心排序是否正确，不需要 softmax。

## 6. 关键设计取舍与常见误区

第一，单位化不是可选项。若不做 L2 归一化，点积会被向量长度主导，温度也会失去意义；归一化后相似度有界，softmax 才稳定。

第二，温度必须学。固定过小或过大的值都会拖慢收敛；但 `exp` 会让参数迅速变大，所以代码用 `clamp(max=100)` 限制上界，这是工程上的数值保护，原论文也有对应处理。

第三，prompt 模板会显著影响零样本精度。模板提供句子上下文，改变文本特征的分布；训练图文对多为描述性句子，而分类时把“类别名”直接送进文本塔，和训练分布不一致，模板就是缩小分布差距的手段。同一类别换几种模板再平均文本特征，通常会得到更稳的结果。

第四，CLIP 的局限性来自数据与目标本身。网页图文对常含噪声、描述不完整；对比目标只判断“配不配”，不检验细粒度空间关系；零样本分类在多类别、细粒度任务上弱于有监督方法，而这些论文结论本课都只做定性理解。

第五，不要把“零样本准确率低”误解为方法无效。本地实验的视觉塔从零训练、文本塔只是字符级 MLP，批量只有 10，测的是目标函数是否能跑通，而不是复现原论文的规模。

## 7. 与本课机制实验的对应

`impl/core.py` 中三个核心类正好对应上面的公式：

- `ImageEncoder`：输入 `(B,3,32,32)`，三层卷积到 `(B,128,1,1)`，展平后线性映射到 `(B,embed_dim)`，尚未归一化。
- `TextEncoder`：字符表 `padding_idx=0`，用 `attention_mask` 做 masked mean（注意先乘 mask 再求和、再除以有效字符数），两层 MLP 输出 `(B,embed_dim)`。
- `MiniCLIP`：持有 `logit_scale = Parameter(log(1/0.07))`；`forward` 里 `scale = exp(logit_scale).clamp(max=100)`，计算 `scale * (U @ V.T)`，再对行和列分别做 `cross_entropy`，最后取平均。

实验设定：`miniclip(vocab_size=21, embed_dim=128)`，示范 145,921 参数；2048 张训练图、512 张测试图；每类每步抽一张、batch=10；600 步；初始零样本准确率 0.0859，训练后 0.3613。这组数字说明对比对齐在极小规模上确实有效。对应的消融可做：换 prompt 模板观察 top-1 变化、把 batch 改成随机抽样观察假负样本影响、固定温度与可学习温度对比。

## 8. 自测与论文阅读提示

合上论文后，尝试回答本课列出的五个问题：对比学习目标是什么、为何需要对称损失；logit scale / temperature 的作用；零样本分类如何用 prompt 实现；prompt 模板为何显著影响精度；图文噪声带来哪些局限。再补充几个自测：为什么必须 L2 normalize？batch 里有两个同类样本时标签为什么会有问题？CLIP 与普通分类器推理方式有何不同？

阅读原论文时建议按这个顺序：先看摘要与第一张图，抓住“自然语言监督+零样本迁移”的主线；再看方法部分的伪代码和多任务目标；然后读实验里的零样本分类协议与 prompt engineering；最后关注作者用线性探针、鲁棒性任务和数据集偏差做的分析。论文里的具体实验数字请以原文为准，本课不转述未经核对的数据。

## 原始论文

- **标题**：Learning Transferable Visual Models From Natural Language Supervision
- **作者**：Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever
- **发表**：ICML 2021（2021）
- **arXiv**：[abs/2103.00020](https://arxiv.org/abs/2103.00020)
- **PDF**：[arxiv.org/pdf/2103.00020](https://arxiv.org/pdf/2103.00020)

## 官方资源

- [官方代码（openai/CLIP）](https://github.com/openai/CLIP)
- [官方博客](https://openai.com/index/clip/)
- [技术文档（Hugging Face CLIP）](https://huggingface.co/docs/transformers/model_doc/clip)
- [官方模型卡（CLIP ViT-B/32）](https://huggingface.co/openai/clip-vit-base-patch32)

## 学习仓库与补充资料

- [OpenCLIP（可复现/可扩展实现）](https://github.com/mlfoundations/open_clip)

## 读完要能回答

1. CLIP 的对比学习目标是什么？为什么需要对称损失？
2. logit scale / temperature 起什么作用？
3. 零样本分类是如何通过 prompt 实现的？
4. 为什么 prompt 模板会显著影响 zero-shot 精度？
5. CLIP 的图文数据噪声带来了哪些局限？

## 机制实验（本地可跑）

用 OpenCLIP 在 CIFAR-10 或 CIFAR-100 图像上做 zero-shot 分类和图文检索；换几组 prompt 模板，记录 top-1 和 R@1，并挑出典型失败样例做误差分析。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：08 · 视觉自监督：对比学习与掩码建模](../08-self-supervised-vision/README.md) · [下一站：10 · SigLIP →](../10-siglip/README.md)
