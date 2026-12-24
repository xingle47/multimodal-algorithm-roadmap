# 07 · ViT

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale**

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

ViT 把图像切成 patch 当作 token，是几乎所有 VLM 视觉编码器的共同起点。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

ViT 把图像切成 patch 当作 token，是几乎所有 VLM 视觉编码器的共同起点。本课要回答：一张图怎样变成 token 序列、patch size 如何影响显存和效果、class token 与全局池化有什么差别、ViT 为什么在大规模预训练后才超过 CNN、分辨率变化时位置编码怎么处理、self-attention 的复杂度是多少。`impl/core.py` 实现一个最小 ViT：patch 卷积嵌入、`[CLS]` token、可学习位置编码、Pre-LN Transformer encoder 和分类头，并在 CIFAR-10 子集上从头训练，与同数据的小 ResNet 对照。

## 2. 前置知识

需要 Transformer encoder 的结构：多头自注意力、LayerNorm、残差、FFN；需要 CNN 的基本概念，尤其是卷积核、步幅和感受野；还要会处理图像张量 $(B,C,H,W)$、`flatten`、`transpose` 以及分类交叉熵。01/02 课的基础可以直接复用。

## 3. 核心概念与公式

设输入图像 $X\in\mathbb{R}^{B\times3\times H\times W}$，patch 边长为 $P$，则每个方向的 patch 数为 $H/P$ 和 $W/P$，序列长度 $N=(H/P)(W/P)$。每个 patch 展平后是 $3P^2$ 维向量，经过一个线性层 $E\in\mathbb{R}^{C\times3P^2}$ 映射到 $C=d_{\text{model}}$ 维。数学上这就是

$$
z_p = E x_p + b
$$

其中 $x_p$ 是该 patch 展平后的像素。工程上用 `nn.Conv2d(in_channels, C, kernel_size=P, stride=P)` 一次完成：它的每个卷积核恰好覆盖一个不重叠 patch，权重形状是 $(C,3,P,P)$，等价于把每个 patch 的 $3P^2$ 个像素乘以一个 $C\times3P^2$ 的矩阵（加上偏置）。因此“patch 卷积”不是额外的 CNN 特征提取，而是把 patch 投影成 token 的一种高效写法。

得到 $N$ 个 patch token 后，在前面拼一个可学习的 `[CLS]` token，序列长度变为 $N+1$。再加上可学习位置编码 $E_{\text{pos}}\in\mathbb{R}^{(N+1)\times C}$，每个 token 位置一个向量。随后经过若干 Transformer block：每个 block 是 pre-LN 的自注意力与 FFN 两个残差子层，

$$
x \leftarrow x + \mathrm{MSA}(\mathrm{LN}(x))
$$

$$
x \leftarrow x + \mathrm{MLP}(\mathrm{LN}(x))
$$

最后取 `[CLS]` 位置的输出 $h_{\text{cls}}\in\mathbb{R}^{C}$，经过 LayerNorm 和线性分类头得到类别 logits。也可以对所有 patch token 做全局平均池化再分类；`[CLS]` 的好处是它一开始就在序列里，可以参与注意力并学习汇总，池化则对分辨率变化更直接，但两者都能工作，不能简单说哪个必然更好。

注意力矩阵是 $(N+1)\times(N+1)$。单头 attention 的分数计算需要 $QK^\top$，复杂度约 $\mathcal{O}(N^2C)$，计算量随 token 数平方增长。$P$ 越小，$N$ 越大：图像细节保留得更多，但序列变长，显存和计算按平方增长；$P$ 越大，序列短、成本低，但每个 token 混合的信息更粗。这是 ViT 的核心取舍。

ViT 缺少卷积的局部性、平移等变性等强先验，因此在小数据上通常需要更强正则或更多数据；原论文的结论也建立在大规模预训练与迁移之上。这里不声称任何具体论文数值，只用“数据规模影响架构优劣”的定性事实。改变输入分辨率时，patch 数会变，位置编码长度也随之不匹配；常见做法是对位置编码做一维/二维插值或重新训练，而不是直接截断或用零填充。本实现的位置编码只覆盖训练时的 $(N+1)$ 个位置，超出不会自动处理。

## 4. 模型结构 / 算法流程与数据流

`PatchEmbedding` 断言 `image_size % patch_size == 0`，计算 `grid=image_size//patch_size`、`num_patches=grid*grid`；前向中 `proj` 输出 $(B,C,\text{grid},\text{grid})$，`flatten(2)` 变成 $(B,C,N)$，`transpose(1,2)` 变成 $(B,N,C)$。`ViTBlock` 复用 `nn.MultiheadAttention`，设置 `batch_first=True`、`need_weights=False`；先 `norm1`，做 $Q/K/V$ 都为 $h$ 的自注意力，残差相加；再 `norm2`，过 `Linear(C,mlp_hidden)→GELU→Linear(mlp_hidden,C)` 的 MLP，再残差。`MiniViT` 的 `cls_token` 形状 $(1,1,C)$，`expand` 到 $(B,1,C)$；`pos_embed` 形状 $(1,N+1,C)$；`blocks` 用 `ModuleList` 堆叠；最终 `norm` 后取 `x[:,0]` 经 `head` 输出。以 CIFAR 配置为例，image 32×32、patch 4、$d_{\text{model}}$ 64，patch 卷积输出 $(B,64,8,8)$，展平后 $N=64$，拼上 cls 得 $(B,65,64)$，这个序列过 block 后仍为 $(B,65,64)$，分类头输出 $(B,10)$。模型参数量为 75,082。

## 5. 训练目标与推理流程

训练目标是 10 类分类交叉熵。数据为 `data/cifar10_tiny.pt`，2048 train / 512 test，AdamW、学习率 2e-3、weight decay 1e-4、batch 64、15 epochs。实际输出中训练损失从 2.1060 降到 1.3780，测试损失 1.6637、测试精度 0.3984；同数据上的 MiniResNet 测试精度 0.5176。这个对照说明：在只有 2048 张图、没有大规模预训练的条件下，ViT 的测试精度低于卷积网络，符合“ViT 数据饥渴”的预期；不是代码写错，也不能据此断言 ViT 架构更差。推理流程与训练前向相同：输入图像 → patch 投影 → 拼 cls → 加位置编码 → 堆叠 block → 取 cls → 分类；评估时切换到 eval 模式，用 argmax 得到类别。`impl/README.md` 还给出了与论文的差异：原论文用 16×16 patch、更大的模型和 ImageNet-21k/JFT 预训练，本实现用 4×4 patch 是为了在 32×32 的 CIFAR 图上有足够 patch 数，没有预训练和复杂增强。

## 6. 关键设计取舍与常见误区

第一，patch 大小不是越小越好：小 patch 提供更细的 token，但 $N$ 变大约平方推高 attention 成本和显存；大 patch 便宜但信息更粗。第二，`[CLS]` 与全局池化都是聚合方式，前者可学习、能参与注意力，后者简单且对输入尺寸变化更友好；本实验用 cls，不应把 cls 说成唯一正确做法。第三，位置编码的形状必须是 $(1,N+1,C)$，且与输入分辨率强绑定；改变分辨率要做插值或重训，不能只加长度。第四，patch 卷积必须 `kernel_size=stride=P` 才是不重叠 patch；如果 stride 不同，就变成重叠 patch，token 数量也变了。第五，ViT 的“全局感受野”是它的优势，但全局注意力也带来 $\mathcal{O}(N^2)$ 的代价；小图用 4×4 patch 后仍有 $64+1$ 个 token，比 16×16 设置便宜。第六，在小数据上，ViT 往往需要强增强、正则或预训练；本实验的低精度是数据规模问题，不是实现 bug。第七，不要只看 accuracy：测试集只有 512 张，单个 checkpoint 的一次结果有波动；应报告多次实验或置信区间。第八，本实现复用了 PyTorch 的 `nn.MultiheadAttention`，因为注意力细节已在 02 课手写过；它的 $Q/K/V$ 投影在模块内部，`need_weights=False` 只是不返回权重，不是不计算注意力。

## 7. 与本课机制实验的对应

`PatchEmbedding` 负责“图像变 token”、`ViTBlock` 负责“token 之间全局交互”、`MiniViT` 负责拼 cls、加位置编码、分类，三者正好对应本课的数据流。`run.py` 打印 train/test 形状、参数量 75,082、patch 数 64、每轮 loss 和精度，并与 MiniResNet 对照。结果中的测试精度 0.3984 与 ResNet 的 0.5176 是理解“归纳偏置与数据规模”的直接证据；README 的机制实验允许加载 timm/官方权重做微调，或对比不同 patch size、$d_{\text{model}}$、层数、数据增强（Mixup/CutMix）的影响。做这些消融时，应固定数据预算和训练轮数，记录数据量、训练轮数和最终精度，而不是只跑一次就下结论。若把实验迁移到真实模型，首先要解决的是预训练权重、输入归一化和位置编码分辨率适配，而不是把 CIFAR 配置直接放大。

## 8. 自测与论文阅读提示

先回答 README 的五个问题，并能对任意 $H$、$W$、$P$ 算出 token 数、位置编码形状和 attention 复杂度。读主论文《An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale》（arXiv:2010.11929）时重点看 patch embedding 的数学定义、`[CLS]` token、位置编码、归纳偏置/数据规模的讨论和不同预训练数据量下的对比；再读官方代码（google-research/vision_transformer）或 timm 实现，对照 `PatchEmbedding`。建议做一个消融：把 patch_size 从 4 改成 8，观察 token 数、参数量、训练时间和精度如何变化；再实现全局平均池化版本，比较 cls 与池化的差别。注意区分“在某个数据规模下的实验现象”和“架构的普遍结论”，不要复述未经核实的论文数值。

## 原始论文

- **标题**：An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
- **作者**：Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby
- **发表**：ICLR 2021（2021）
- **arXiv**：[abs/2010.11929](https://arxiv.org/abs/2010.11929)
- **PDF**：[arxiv.org/pdf/2010.11929](https://arxiv.org/pdf/2010.11929)

## 官方资源

- [官方代码（google-research/vision_transformer）](https://github.com/google-research/vision_transformer)
- [技术文档（Hugging Face ViT）](https://huggingface.co/docs/transformers/model_doc/vit)

## 学习仓库与补充资料

- [lucidrains/vit-pytorch（从零实现）](https://github.com/lucidrains/vit-pytorch)
- [timm 的 ViT 实现与预训练权重](https://github.com/huggingface/pytorch-image-models)

## 读完要能回答

1. 一张图是怎样变成一串 token 的？patch size 如何影响显存和效果？
2. class token 和全局池化有什么差别？
3. ViT 为什么在大规模预训练后才会超过 CNN？
4. 分辨率变化时位置编码如何处理？
5. ViT 的 self-attention 计算复杂度是什么？

## 机制实验（本地可跑）

实现一个 ViT-Tiny，在 CIFAR-10 上从头训练；或加载 timm/官方权重做微调。与相近参数量的 ResNet 对比，记录数据量、训练轮数和最终精度。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：06 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE](../../02-llm-basics/06-llm-inference-efficiency/README.md) · [下一站：08 · 视觉自监督：对比学习与掩码建模 →](../08-self-supervised-vision/README.md)
