# 60 · InternVL 知识点与原理讲解

## 1. 这课解决什么问题

InternVL 关注一个朴素的问题：多模态模型的视觉一侧是否也该像语言模型一样“做大”？CLIP 用图文对比学习做对齐，BLIP-2 用 Q-Former 把图像压成少量 query，LLaVA 用 MLP 把全部视觉 token 投进 LLM。InternVL 的代表性路线是把视觉编码器扩展到 6B 级别，再用可学习 query 式连接器与语言模型对齐，并在 OCR、图表、文档等任务上体现高分辨率细节的价值。

读这课要能回答：为什么放大视觉编码器；视觉编码器与 LLM 如何对齐；OCR/图表优势来自哪里；与 CLIP、BLIP-2、LLaVA 的训练目标有何不同；大视觉编码器的推理成本如何控制。机制实验不复现 6B 模型，而是用小 CNN 模拟“宽度缩放”，用可学习 query 模拟“视觉-语言对齐”，在 CIFAR 子集上观察参数增长与准确率的关系。

## 2. 前置知识

需要知道卷积、批归一化与 ReLU；注意力的 Query/Key/Value、自注意力与交叉注意力；残差连接和 LayerNorm；分类网络与交叉熵；张量形状约定 $(B,N,D)$；训练集/测试集、过拟合和参数量。数学上先理解 $\mathrm{Attn}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})V$：$Q$、$K$、$V$ 是维度相同的矩阵，softmax 按行归一化，输出是 $V$ 的加权和。LayerNorm 则对每个 token 的特征维做归一化，稳定训练。

## 3. 核心概念与公式

图像经视觉编码器变成 $N$ 个 $D$ 维 token，记 $X\in\mathbb{R}^{N\times D}$。本课 CNN 的宽度 $w$ 决定通道数，最终 $D=4w$；三层卷积（两次 $\mathrm{stride}=2$、一次 $\mathrm{stride}=1$）后特征图为 $8\times8$，故 $N=64$。

连接器有 $q=8$ 个可学习 query，记 $Q_0\in\mathbb{R}^{q\times D}$。先做 query 自注意力，让不同 query 相互协调：$Q_1=Q_0+\mathrm{MHA}(\mathrm{LN}(Q_0),\mathrm{LN}(Q_0),\mathrm{LN}(Q_0))$。再让 query 读取图像 token：$Q_2=Q_1+\mathrm{MHA}(\mathrm{LN}(Q_1),X,X)$。最后前馈：$Q_3=Q_2+\mathrm{MLP}(\mathrm{LN}(Q_2))$。其中 MHA 是带残差接口的多头注意力，LN 是 LayerNorm；$Q_2$、$Q_3$ 的形状都是 $(B,q,D)$。池化 $z=(1/q)\sum_i Q_3[i]$ 得 $(B,D)$，再过 LayerNorm 与线性分类头输出 $(B,10)$。

query 相当于“固定的读取槽”：通过交叉注意力从 64 个图像 token 中抽取信息。$q$ 越少，交给下游 LLM 的 token 越少，上下文和显存越省，但也可能丢失细节。这与 Q-Former、Perceiver Resampler 同源，区别在于 InternVL 把视觉编码器本身也做得很大。

## 4. 模型结构 / 算法流程与数据流

`core.py` 的结构分三层：

- $\mathrm{InternVisionEncoder}(\mathrm{width})$：$\mathrm{Conv2d}(3,w,3,\mathrm{s2})\to\mathrm{BN}\to\mathrm{ReLU}$；$\mathrm{Conv2d}(w,2w,3,\mathrm{s2})\to\mathrm{BN}\to\mathrm{ReLU}$；$\mathrm{Conv2d}(2w,4w,3,\mathrm{s1})$。输入 $(B,3,32,32)$，中间特征依次为 $(B,w,16,16)$、$(B,2w,8,8)$、$(B,4w,8,8)$，flatten(2).transpose(1,2) 后得到 $(B,64,4w)$。
- $\mathrm{QLLaMAAligner}(\mathrm{d\_model}=4w,\mathrm{n\_heads}=4,\mathrm{num\_queries}=8)$：query_tokens 形状 $(1,q,D)$，expand 成 $(B,q,D)$；query 自注意力、query 对图像的交叉注意力、FFN 都带残差和 Pre-LN；输出 $(B,q,D)$。
- MiniInternVL：image_encoder $\to$ aligner $\to$ 对 query 求平均 $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(D,10)$。输入 $(B,3,32,32)$，输出 logits $(B,10)$。

参数量随宽度增长：$\mathrm{width}=16$ 时 75,210，$\mathrm{width}=32$ 时 294,794，约 4 倍。原因是卷积通道和线性层维度都按 $w$ 放大；本课用两层 stride-2 固定了 token 数 64，而真实 InternVL 处理动态分辨率时，token 数会随分辨率增长。

## 5. 训练目标与推理流程

本课做图像分类，用交叉熵：$L=-1/B\cdot\sum_b\log p(y_b\mid x_b)$，其中 $p=\mathrm{softmax}(\mathrm{logits})$。`run.py` 的 train_one 分别对 $\mathrm{width}=16$ 和 $\mathrm{width}=32$ 训练 12 个 epoch，batch=64，AdamW，lr=2e-3，weight_decay=1e-4，随机种子 1337；evaluate 在 512 张测试图上算平均 loss 与 top-1 准确率（argmax 与标签比较）。

论文中的 InternVL 不是分类，而是自回归生成：对齐阶段训练视觉编码器/连接器，使 LLM 能根据图像回答或续写；指令微调阶段再做多任务 SFT。其目标可理解为在图文序列上最大化正确回答 token 的对数似然。推理时先把图像编码成视觉 token，经连接器映射到 LLM 的表示空间，再与文本 token 拼接，由 LLM 逐 token 生成；视觉 token 数是延迟与显存的主要来源，常通过分辨率控制、token 压缩、量化和 KV cache 管理来控制成本。本课只有 2048 张 CIFAR 图，结论仅用于说明接口与容量—数据匹配问题。另外，原论文的视觉编码器并非与 LLM 同时从零训练，而是先在大规模图像或图文数据上把视觉基础模型训好，再做对齐与指令微调；这也解释了为什么小数据从零训练难以复现缩放收益。

## 6. 关键设计取舍与常见误区

第一，“视觉编码器越大越好”不成立。容量越大，需要的预训练数据和计算越多。本课 $\mathrm{width}$ 从 16 增到 32，参数约 4 倍，但 test_acc 从 0.3828 降到 0.3672，这是小数据下的过拟合/优化不足信号，不能外推为“真实 InternVL 放大无用”；论文的 6B 编码器依赖大规模视觉数据。实验中两个宽度共享数据、优化器和训练轮数，只有宽度变化，这是受控对照；但单次随机种子、2048 张图的结果仍不能排除方差与超参数影响。

第二，连接器不是可有可无的投影层。MLP projector 保留较多 token，Q-Former/Resampler/QLLaMA 式 query 连接器输出固定数量，节省 LLM 上下文；压缩越强，越需要数据与对齐目标防止信息丢失。query 数量、层数和注意力头数都会影响表达力与计算量。

第三，OCR/图表优势不是一个模块单独带来的，而是高分辨率输入、强视觉编码器、相关数据与训练目标共同作用；本课的 $32\times32$ 小图和分类头无法验证 OCR 优势。

第四，成本核算要完整：自注意力随序列长度平方增长，交叉注意力随 $q\times N$ 增长；视觉侧放大后，编码器计算、显存和送入 LLM 的 token 数都要计入。

## 7. 与本课机制实验的对应

`impl/core.py` 中，InternVisionEncoder 对应视觉编码器缩放，QLLaMAAligner 对应视觉-语言对齐与压缩，MiniInternVL 把二者接上分类头。`impl/run.py` 的 train_one 对两个 $\mathrm{width}$ 做同一套训练与评估，evaluate 返回平均 loss 与准确率。

本地 results.md 的结果：$\mathrm{width}=16$ 参数 75,210，test_acc=0.3828，test_loss=1.6593；$\mathrm{width}=32$ 参数 294,794，test_acc=0.3672，test_loss=1.7578。注意同一进程内第一次训练承担 CUDA/内核初始化开销，报告中的 17.19s 与 1.79s 不能直接比较速度；参数量与准确率才是本实验的对照量。可进一步做消融：改变 $\mathrm{num\_queries}$（4/8/16）、冻结视觉编码器只训练对齐器、减少训练数据，观察容量与数据关系是否复现；若把宽度与数据量交叉做 $2\times2$ 对照，更能区分数据不足与优化困难。

## 8. 自测与论文阅读提示

自测：1）为什么 InternVL 要放大视觉编码器，代价是什么？2）$q$ 个 query 如何减少 LLM 上下文？3）$\mathrm{width}=32$ 为什么没有更好？4）aligner 与 projector 的区别？5）输入 $448\times448$ 时，token 数如何估算？

阅读论文时先看摘要与引言，把握“视觉基础模型缩放+对齐”的主线；再读方法与数据/训练阶段、连接器结构；最后看 OCR/图表评测与消融。注意论文的实验规模与训练设置和本课 toy 实验不可直接比较，也不要把本课结果说成论文结论。论文页面：https://arxiv.org/abs/2312.14238
