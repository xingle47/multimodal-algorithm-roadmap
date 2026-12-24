# 08 · 视觉自监督：对比学习与掩码建模

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**A Simple Framework for Contrastive Learning of Visual Representations**

> **提示**：本课是 CLIP 的前置，不是要你把 SimCLR/MAE/DINO 都复现一遍；重点是理解对比式与生成式自监督的目标差异。

## 先修

07 · ViT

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

CLIP 不是从零发明的“图文对齐”。它之前有 SimCLR/MoCo 的对比学习、MAE/BEiT 的掩码建模和 DINO 的自蒸馏。理解这些目标，才能判断一个视觉编码器为什么好、数据效率为什么高。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

CLIP 不是从零发明的“图文对齐”。它之前有 SimCLR/MoCo 的对比学习、MAE/BEiT 的掩码建模和 DINO 的自蒸馏。理解这些目标，才能判断一个视觉编码器为什么好、数据效率为什么高。本课不要求复现所有方法，而是抓住两条主线：对比式自监督（让同一张图的两个增强视图靠近、不同图远离）和生成式/掩码式自监督（遮住一部分 patch 再重建）。`impl/core.py` 实现 NT-Xent、InfoNCE、两视图增强、线性 probe 和最小 MAE，用来检查公式和训练流程。

## 2. 前置知识

需要 07 课的 ViT、patch 与位置编码，CNN 和全局平均池化，以及 01/03 课的交叉熵、softmax、embedding 归一化和训练循环。理解线性 probe 的含义很重要：冻结编码器，只训练一个线性分类头，用它衡量特征本身的可分性。还建议知道“正样本/负样本”在对比学习中的定义，以及余弦相似度。

## 3. 核心概念与公式

**NT-Xent 与 InfoNCE。** 对一张图做两次随机增强得到 view1、view2，编码后得到 $z_1$、$z_2\in\mathbb{R}^d$。先把表示做 L2 归一化，使内积等于余弦相似度；温度 $\tau$ 控制分布的尖锐程度。SimCLR 的 NT-Xent 把 $2B$ 个表示拼在一起，对每个 $i$ 选其同一图像的另一个视图作为正样本，其余 $2B-2$ 个作为负样本，损失是

$$
L=-\frac{1}{2B}\sum_i\log\left[\frac{\exp(\mathrm{sim}(z_i,z_{i^+})/\tau)}{\sum_{k\ne i}\exp(\mathrm{sim}(z_i,z_k)/\tau)}\right]
$$

InfoNCE 是更一般的单向形式：给 anchor 和 positive，在一批 positive 中把对应者当正样本，写成

$$
L=-\frac{1}{B}\sum_i\log\left[\frac{\exp(\mathrm{sim}(a_i,p_i)/\tau)}{\sum_j\exp(\mathrm{sim}(a_i,p_j)/\tau)}\right]
$$

$\tau$ 越小，softmax 越尖，模型更关注困难负样本，也更容易不稳定；$\tau$ 越大，分布越平，负样本影响更均匀。负样本不够时，模型容易把所有表示压到相近方向，所以 batch 大小、队列或跨设备负样本很关键。MoCo 用动量编码器（参数缓慢更新：$\theta_k\leftarrow m\theta_k+(1-m)\theta_q$）生成稳定 target，并维护一个 key 队列，解决小 batch 下负样本不足和 target 剧烈变化的问题。

**掩码建模。** MAE 把图像切成 patch，随机遮住高比例（如 75%）的 patch，编码器只处理可见 patch，解码器接收 mask token 和编码结果，重建被遮住的像素，损失只在被 mask 的位置计算 MSE。高 mask 比例让任务更难、更少冗余，并减少编码器的计算量；编码器/解码器通常不对称，解码器更轻。BEiT 先把图像映射成离散视觉 token（例如用 dVAE 码本），再像 BERT 一样预测被遮位置的离散 token；CLIP 则在图文对上学连续特征的对齐，目标与 BEiT 的离散重建不同。

**自蒸馏与表示评估。** DINO 用 teacher-student：student 和 teacher 对同一图像的不同视图输出分布，最小化交叉熵，teacher 由 student 的指数滑动平均得到，并通过 centering/sharpening 防止坍缩；这种自蒸馏能在无标签下学到语义结构。BEiT 的离散 token 可作为掩码预测目标。线性 probe 是冻结编码器后训练线性层，用测试精度衡量特征质量；它不是“微调”，也不使用自监督标签。

## 4. 模型结构 / 算法流程与数据流

`augment` 将图像反射填充 pad=4，随机裁回 size=32，按 50% 概率水平翻转，再随机调整亮度和对比度并 clamp 到 $[0,1]$；`two_views` 对同一 batch 独立调用两次，得到两个视图作为正样本。`nt_xent_loss` 把 $z_1$、$z_2$ 各 L2 归一化后拼成 $(2B,d)$，计算 $(2B,2B)$ 相似度矩阵，对角线置为极小值，标签把 $0,\ldots,B-1$ 指向 $B,\ldots,2B-1$、反之亦然，最后交叉熵；`info_nce_loss` 只算 anchor 与 positive 的 $(B,B)$ 矩阵并取对角线为正。`SmallCNN` 用三层 stride=2 卷积加 BatchNorm/ReLU，32→16→8→4，再全局平均池化得到 128 维特征；`ProjectionHead` 是 128→128→64 的两层 MLP。`extract_features` 在 eval 下分批提取特征，`fit_linear_probe` 只训练一个线性分类头。`patchify` 用 `unfold` 把 $(B,3,32,32)$ 变成 $(B,N=16,D=192)$ 的 patch 序列；`random_visible_indices` 按 $\text{mask\_ratio}$ 选可见下标；`PatchMAE` 只把可见 patch 送入 encoder，把 mask token 铺满其余位置，加上可见 patch 的全局平均上下文和位置嵌入，再 decoder 重建，只在被 mask 的 patch 上算 MSE。

## 5. 训练目标与推理流程

对比实验在 1024 train / 256 test、10 类的小数据上训练 60 步：实际输出中 NT-Xent 从 step 0 的 5.1095 降到 step 30 的 2.5214、step 59 的 2.2668，InfoNCE 从 4.4231 降到 1.6776；特征形状 $(128,128)$，投影 $(128,64)$，相似度矩阵 $(256,256)$。冻结编码器做线性 probe，训练精度 0.6182、测试精度 0.3984；同数据的监督基线测试精度为 0.3711。这个 toy 对照只说明该设置下特征可用，不能推出“自监督一定优于监督”。MAE 实验的 patch 序列为 $(1024,16,192)$，$\text{mask\_ratio}=0.25/0.50/0.75$ 时可见 patch 数分别为 12/8/4，masked MSE 为 0.0461/0.0481/0.0487。数值很接近，不代表 mask 比例无关紧要；在这套非常小的线性编码器和短训练里，重建更依赖于可见上下文，需更多实验才能下结论。推理/评估流程是：预训练编码器 → 冻结 → 提取特征 → 训练线性 probe → 在测试集评估；对比学习本身不需要标签，但线性 probe 需要。

## 6. 关键设计取舍与常见误区

第一，对比学习完全由“正样本定义”和增强策略决定；增强过强会破坏语义，过弱则学不到不变性。第二，NT-Xent 与 InfoNCE 的损失常数值不能直接比较：前者是 $2B$ 分类、双向对称，后者是 $B$ 个 positive 的单向形式；实验里两者数值不同是定义差异。第三，温度不是越大越好或越小越好，要配合 batch/负样本数调整。第四，MoCo 的动量编码器和队列解决负样本与 target 一致性问题；队列中的 key 没有梯度，teacher 不能和 student 完全共享参数。第五，MAE 的高 mask 比例配合“只编码可见 patch”才省计算；mask token 是在 decoder 输入处补的，不是 encoder 输入；重构损失只算被 mask 位置，否则模型可以复制可见像素。第六，DINO 的 teacher-student 需要停止梯度、EMA 和 centering/sharpening，否则容易表示坍缩；不是简单的“两个网络一起训练”。第七，BEiT 是离散 token 分类/重建，CLIP 是图文对的连续特征对比，不能混为一谈。第八，线性 probe 结果受数据划分、增强和训练轮数影响；本实验数据很小，测试精度波动大，不能当 SOTA。第九，这些自监督方法决定视觉编码器的可迁移性，但 VLM 中还要考虑冻结还是微调、图像分辨率、与语言塔的对齐方式。

## 7. 与本课机制实验的对应

`augment`/`two_views` 对应“正样本生成”，`nt_xent_loss`/`info_nce_loss` 对应两种对比目标，`SmallCNN`/`ProjectionHead` 对应编码器与投影头，`extract_features`/`fit_linear_probe` 对应“冻结特征 + 线性评估”，`patchify`/`random_visible_indices`/`PatchMAE` 对应 MAE 的 mask 与重建。`run.py` 打印每 30 步的 NT-Xent/InfoNCE、特征和相似度形状、线性 probe 与监督基线的 train/test 精度，以及不同 $\text{mask\_ratio}$ 下的可见 patch 数和 masked MSE。这些输出验证了：相似度矩阵形状正确、对比损失确实下降、线性 probe 流程完整、patch 序列与 mask 逻辑可用。README 的真实任务是用 MAE 或 DINOv2 小型预训练编码器做线性 probe，并与从头训练的 ResNet 在同样数据预算下比较，记录数据量、冻结/解冻和精度；这会把 toy 结论放到更真实的尺度上检验。

## 8. 自测与论文阅读提示

先回答 README 的六个问题，尤其要能解释“为什么同一张图的两个增强视图是正样本”“为什么 MAE 只编码可见 patch”“DINO 为什么需要 teacher”。读主论文《A Simple Framework for Contrastive Learning of Visual Representations》（arXiv:2002.05709）时关注增强组合、NT-Xent、batch size 和线性 probe；扩展读 MoCo（arXiv:1911.05722）、MAE（arXiv:2111.06377）、DINO（arXiv:2104.14294）、BEiT（arXiv:2106.08254），最后再读 CLIP 以理解“连续图文对齐”与“离散掩码重建/对比学习”的区别。建议动手做：固定编码器和数据，仅改变温度或 $\text{mask\_ratio}$，记录线性 probe 和重建损失，并画成表。注意所有数值只来自本课 toy 实验或论文的定性描述，不要编造论文指标，也不要把小数据实验写成 SOTA。

## 原始论文

- **标题**：A Simple Framework for Contrastive Learning of Visual Representations
- **作者**：Ting Chen, Simon Kornblith, Mohammad Norouzi, Geoffrey Hinton
- **发表**：ICML 2020（2020）
- **arXiv**：[abs/2002.05709](https://arxiv.org/abs/2002.05709)
- **PDF**：[arxiv.org/pdf/2002.05709](https://arxiv.org/pdf/2002.05709)

## 扩展论文

- [Momentum Contrast for Unsupervised Visual Representation Learning (1911.05722)](https://arxiv.org/abs/1911.05722)
- [Masked Autoencoders Are Scalable Vision Learners (2111.06377)](https://arxiv.org/abs/2111.06377)
- [Emerging Properties in Self-Supervised Vision Transformers (2104.14294)](https://arxiv.org/abs/2104.14294)
- [BEiT: BERT Pre-Training of Image Transformers (2106.08254)](https://arxiv.org/abs/2106.08254)

## 官方资源

- [SimCLR 官方仓库（TensorFlow）](https://github.com/google-research/simclr)
- [MAE 官方仓库（PyTorch）](https://github.com/facebookresearch/mae)

## 学习仓库与补充资料

- [sthalles/SimCLR（PyTorch）](https://github.com/sthalles/SimCLR)
- [MoCo 官方仓库（PyTorch）](https://github.com/facebookresearch/moco)
- [DINO 官方仓库（PyTorch）](https://github.com/facebookresearch/dino)
- [OpenCLIP（CLIP/对比学习参考实现）](https://github.com/mlfoundations/open_clip)

## 读完要能回答

1. NT-Xent loss 为什么用同一张图的两个增强视图作为正样本？temperature 控制什么？
2. MoCo 的 momentum encoder 和队列在解决什么问题？为什么不能只用普通负样本？
3. MAE 为什么 mask 比例很高（如 75%）还只编码可见 patch？
4. DINO 的 teacher-student 自蒸馏为什么能学到语义结构？
5. BEiT 的离散视觉 token 是怎么来的？和 CLIP 的连续特征有什么不同？
6. 这些自监督方法怎样影响 VLM 的视觉编码器迁移性？

## 机制实验（本地可跑）

实现 NT-Xent、InfoNCE 和简单的两视图增强（随机裁剪/翻转/颜色抖动）；在 CIFAR-10 子集上训练一个小 CNN，做线性 probe 对比 supervised 基线；再实现 MAE 的 patch 随机 mask 和重建 loss，检查 mask ratio 对重建损失的影响。

## 真实任务（作品集）

下载 MAE 或 DINOv2 的一个小型预训练编码器，冻住 backbone 做线性 probe（CIFAR-10/100 或小型分类集）；与从头训练的 ResNet 使同样的数据预算对比，报告数据量、冻结/解冻和线性 probe 精度。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：07 · ViT](../07-vit/README.md) · [下一站：09 · CLIP →](../09-clip/README.md)
