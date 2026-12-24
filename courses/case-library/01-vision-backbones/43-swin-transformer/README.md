# 43 · Swin Transformer

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Swin Transformer: Hierarchical Vision Transformer using Shifted Windows**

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

Swin 把 ViT 改造成层级式特征图，并用窗口注意力控制计算量。它是检测、分割、OCR 一类任务常用的视觉 backbone。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

Swin 的核心不是“把 ViT 的注意力改小”，而是同时改了三件事：把注意力限制在局部窗口、用移位窗口让相邻窗口交换信息、用 PatchMerging 构造多尺度层级。三者合起来，才得到既能控制计算量、又能服务检测和分割的视觉 backbone。

## 1. 这课解决什么问题

ViT 把图像切成固定大小的 patch，所有 token 做全局自注意力。设 token 数为 $N$，则注意力矩阵是 $N\times N$，计算量随 $N^2$ 增长；图像分辨率提高时，$N$ 增长很快，显存和延迟都难以承受。同时 ViT 通常只输出一个尺度的特征图，而目标检测、语义分割需要“高分辨率细节 + 低分辨率语义”的多尺度特征。

Swin 要解决的是：在不放弃 Transformer 表达力的前提下，把复杂度降到与图像大小近似线性，并产生类似 CNN 的层级特征。它用窗口注意力把每个 token 的比较范围限制在 $w\times w$ 的局部窗口；用移位窗口（shifted window）让信息跨过窗口边界；用 PatchMerging 让空间尺寸逐级减半、通道逐级加倍。读完后应能解释：窗口注意力如何降复杂度、移位为什么能扩大感受野、PatchMerging 如何产生多尺度、相对位置偏置与绝对位置编码的区别，以及 Swin 为什么更适合检测和分割。

## 2. 前置知识

需要先理解 ViT 的基本流程：图像切 patch、线性投影成 token、加位置信息、堆叠“多头自注意力 + MLP”的 Transformer block。自注意力公式为

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

其中 $Q$、$K$、$V$ 的形状都是 $(N,d)$，$d_k$ 是每个头的维度，除以 $\sqrt{d_k}$ 是为了稳定 softmax 的数值范围。还要知道 LayerNorm、残差连接、MLP、多头注意力的形状变换，以及张量在 $(B,H,W,C)$ 与 $(B,N,C)$ 两种布局之间的转换。复杂度分析只需数“有多少对 token 参与比较”，不必先学检测或分割。

## 3. 核心概念与公式

设特征图高 $H$、宽 $W$，token 数 $N=H\cdot W$，窗口边长 $w$（以 token 计），窗口数 $n_W=(H/w)(W/w)$。全图自注意力要比较 $N^2$ 对 token；窗口注意力只在每个窗口内比较，每个窗口有 $w^2$ 个 token，因此总比较次数为

$$
n_W\cdot(w^2)^2=\frac{HW}{w^2}\cdot w^4=HW\cdot w^2=N\cdot w^2
$$

当 $w$ 固定时，复杂度从 $\mathcal{O}(N^2)$ 降到 $\mathcal{O}(N\cdot w^2)$，对图像大小近似线性。以本课 $8\times8$ 特征图、$w=4$ 为例：$N=64$，$n_W=4$，每个窗口 16 个 token；全图比较 4096 对，窗口内共 $4\times256=1024$ 对。第二阶段 $4\times4$、$w=2$ 时，$N=16$，$n_W=4$，每个窗口 4 个 token，全图 256 对、窗口内 64 对。

窗口注意力还会加一个可学习的相对位置偏置：

$$
\mathrm{Attn}=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+B\right)V
$$

$B$ 的每个元素对应一对 token 的相对位移 $(\Delta h,\Delta w)$，取值范围是 $-(w-1)$ 到 $w-1$，因此需要 $(2w-1)^2$ 个偏置值，每个头一份。实现上先把二维位移压成一维索引，再用 `relative_bias` 查表。相对偏置让模型学习“相邻/对角/远处”的相对关系，而不是记住某个绝对坐标；它加在注意力 logits 上，不是加在输入 token 上。

移位窗口的做法是：对特征图做循环移位 `torch.roll(x, shifts=(-s,-s), dims=(1,2))`，再按 $w$ 切窗口。这样上一层的窗口边界被错开，新窗口会覆盖原来的相邻区域。循环移位会把图像边缘卷到另一侧，导致原本不相邻的区域进入同一窗口，所以必须加 mask：给每个位置一个区域编号，同一窗口内编号不同的位置在 softmax 前加上 $-100$，使其权重近似为 $0$。计算完后再反向 roll 回去，保持空间位置不变。

PatchMerging 把 $2\times2$ 相邻 token 拼成 $4C$ 维，再经 LayerNorm 和线性层降到 $2C$：

$(B,H,W,C)$ $\to$ 四个 $(B,H/2,W/2,C)$ 拼接 $\to$ $(B,H/2,W/2,4C)$ $\to$ $\mathrm{Linear}(4C\to2C)$ $\to$ $(B,H/2,W/2,2C)$。

这不是平均池化，而是可学习的下采样；空间减半、通道加倍，形成层级。

## 4. 模型结构 / 算法流程与数据流

本课 `impl/core.py` 的数据流是：

$(B,3,32,32)$ $\to$ `PatchEmbed`（$4\times4$ 卷积）$\to$ $(B,8,8,48)$

$\to$ stage1：`SwinBlock(48,3,w=4,shift=0)` $\to$ `SwinBlock(48,3,w=4,shift=2)` $\to$ $(B,8,8,48)$

$\to$ `PatchMerging` $\to$ $(B,4,4,96)$

$\to$ stage2：`SwinBlock(96,6,w=2,shift=0)` $\to$ `SwinBlock(96,6,w=2,shift=1)` $\to$ $(B,4,4,96)$

$\to$ 对 $H$、$W$ 求平均 $\to$ $(B,96)$ $\to$ LayerNorm $\to$ $\mathrm{Linear}(96,10)$。

每个 `SwinBlock` 的顺序是：LayerNorm $\to$ 可选循环移位 $\to$ `window_partition` 切窗口 $\to$ `WindowAttention`（带 mask）$\to$ `window_reverse` 还原 $\to$ 可选反向移位 $\to$ 加残差；然后 LayerNorm $\to$ MLP $\to$ 加残差。`window_partition` 把 $(B,H,W,C)$ 变成 $(B\cdot n_W,w^2,C)$，`window_reverse` 再还原。`compute_mask` 用行、列切片给不同区域编号，经 `window_partition` 后做差，得到 $(n_W,w^2,w^2)$ 的 mask，不同区域填 $-100$。

`WindowAttention` 内部一次线性投影生成 $QKV$，reshape 成多头，计算 $QK^\top$ 后加相对偏置，再乘 mask、softmax、乘 $V$、合并头并输出投影。`PatchMerging` 负责 $8\times8\to4\times4$、$48\to96$。`MiniSwin` 把上述模块串起来，最后全局平均池化并分类。

## 5. 训练目标与推理流程

本课用交叉熵训练 10 类分类，优化器为 AdamW、学习率 2e-3、weight_decay 1e-4、batch 64、15 epochs。`impl/run.py` 的 `main` 固定随机种子并调用 `evaluate` 统计测试 loss 和准确率。`impl/results.md` 报告 MiniSwin 有 210,220 个参数，最终 test_acc=0.3906；同一份结果还列出 MiniResNet 51.76%、MiniViT 39.84% 的对照。在只有 2048 张训练图、全部从零训练的条件下，ResNet 更强，这与“卷积先验在数据少时更省样本”一致；Swin 的优势通常依赖更大数据、更长训练和预训练。

推理时切换到 eval 模式，前向得到 logits 后取 argmax。真实 Swin 在分类任务上通常先在大规模数据上预训练，再微调；在检测/分割任务上则把不同 stage 的特征图送入 FPN、检测头或分割头，而不是只做全局池化。本课没有实现检测/分割头，也没有加载 timm 预训练权重，因此不能把 39.06% 当作 Swin 的通用性能结论。

## 6. 关键设计取舍与常见误区

**窗口大小是效率与上下文的权衡。** $w$ 越大，每个 token 能看到的局部范围越大，但窗口内注意力按 $w^2$ 增长；$w$ 越小越省，但需要更多层或移位来扩大感受野。Swin 通过“窗口内注意力 + 移位窗口”在局部性和全局性之间折中，而不是一味增大窗口。

**移位窗口必须配 mask。** 循环移位不是简单的“换一个网格切分”，它会把边缘区域卷到另一侧。没有 mask，原本不相邻的区域会互相注意，破坏空间局部性；mask 的作用是让同一窗口内来自不同区域的 token 不交换信息。实现时还要记得把结果 roll 回去，否则空间位置会错位。

**相对位置偏置不是绝对位置编码。** 绝对位置编码通常加在输入 token 上，告诉模型“你在第几行第几列”；相对偏置加在注意力分数上，告诉模型“你和我相差多少”。Swin 使用相对偏置，因此对平移更友好，也不需要为每个绝对坐标单独学习向量。两者不是互斥概念，但本课实现只用了相对偏置。

**PatchMerging 不是池化。** 它把 $2\times2$ 邻域拼接后做线性变换，保留并重组信息；平均池化只是取均值。PatchMerging 的可学习性让下采样过程能适应任务，但参数和计算也更多。

**层级结构为什么服务检测/分割。** 检测需要小目标的细节，分割需要逐像素的语义，二者都依赖多尺度特征。Swin 的 stage1 是 $8\times8$、stage2 是 $4\times4$，通道从 48 增到 96；这种“空间变小、语义变强”的层级与 CNN backbone 类似，方便接 FPN 等结构。ViT 的单一尺度特征需要额外设计才能获得同样的多尺度表示。

**常见误区。** “Swin 只是把 ViT 的注意力换成局部窗口”忽略了移位和 PatchMerging；“窗口注意力已经足够，不需要全局交互”错误，跨窗口信息要靠移位或全局层；“Swin 一定比 ResNet 强”也不成立，数据规模和预训练会改变结论；“相对位置偏置就是位置编码”混淆了加在输入和加在注意力上的区别。

## 7. 与本课机制实验的对应

`impl/core.py` 的函数与机制一一对应：`window_partition`/`window_reverse` 负责窗口切分与还原，`WindowAttention` 实现带相对偏置的窗口内多头注意力，`SwinBlock.compute_mask` 生成移位 mask，`PatchMerging` 实现层级下采样，`PatchEmbed` 把图像变成 token，`MiniSwin` 串起两阶段。`impl/run.py` 的 `evaluate` 和 `main` 负责训练与测试。

`impl/results.md` 验证了：PatchEmbed 输出 $(B,8,8,48)$；窗口切分后注意力在窗口内进行；$\mathrm{shift}=2$ 和 $\mathrm{shift}=1$ 的移位与 mask 路径能正常前向/反向；PatchMerging 产生 $(B,4,4,96)$；最终准确率 39.06%，高于随机 10%。这些是机制正确性的证据，不是论文复现。

课程 README 的机制实验还建议用 timm 加载 Swin-T 微调并打印各 stage 的 feature map 尺寸；当前 `impl` 没有使用 timm，也没有检测/分割头，因此这部分需要额外写脚本完成。可以在现有 MiniSwin 上做消融：去掉 shift、去掉 mask、去掉相对偏置、改变窗口大小、去掉 PatchMerging，观察准确率和训练稳定性；也可以把 stage 特征图尺寸打印出来，核对 $8\times8\to4\times4$ 的层级变化。

## 8. 自测与论文阅读提示

合上材料回答：1）窗口注意力如何把复杂度从 $\mathcal{O}(N^2)$ 降到 $\mathcal{O}(N\cdot w^2)$？2）shifted window 为什么能扩大感受野，mask 为什么不能省？3）PatchMerging 如何产生多尺度特征？4）相对位置偏置和绝对位置编码的区别是什么？5）为什么 Swin 比普通 ViT 更适合检测和分割？6）如果去掉移位窗口，模型会失去什么？

阅读 Swin 原文（arXiv:2103.14030）时，先看整体架构图和“窗口注意力 + 移位窗口”两节，再对照复杂度表理解 $\mathcal{O}(N\cdot w^2)$ 的来源；然后看相对位置偏置、PatchMerging 和消融实验，最后看检测/分割迁移结果。注意论文的 ImageNet/COCO/ADE20K 数字与本课 $32\times32$、2048 张图的 toy 结果不是同一规模。读完后用一段话说明：Swin 的层级结构如何同时服务分类、检测和分割，以及为什么“局部窗口 + 移位”比“全图注意力”更适合高分辨率视觉输入。

## 原始论文

- **标题**：Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
- **作者**：Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, Baining Guo
- **发表**：ICCV 2021（2021）
- **arXiv**：[abs/2103.14030](https://arxiv.org/abs/2103.14030)
- **PDF**：[arxiv.org/pdf/2103.14030](https://arxiv.org/pdf/2103.14030)

## 官方资源

- [官方代码（microsoft/Swin-Transformer）](https://github.com/microsoft/Swin-Transformer)
- [技术文档（Hugging Face Swin）](https://huggingface.co/docs/transformers/model_doc/swin)

## 学习仓库与补充资料

- [timm 的 Swin 实现与预训练权重](https://github.com/huggingface/pytorch-image-models)
- [官方仓库中的检测/分割配置示例](https://github.com/microsoft/Swin-Transformer)

## 读完要能回答

1. 窗口注意力如何把复杂度从全图的平方级降下来？
2. shifted window 为什么能扩大感受野？
3. patch merging 如何产生多尺度特征？
4. 相对位置偏置和绝对位置编码的区别是什么？
5. 为什么 Swin 比普通 ViT 更适合检测和分割？

## 机制实验（本地可跑）

用 timm 加载 Swin-T，在一个小型分类数据集上微调；打印不同 stage 的 feature map 尺寸，解释层级结构如何为检测/分割服务。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：42 · ResNet](../42-resnet/README.md) · [下一站：44 · VLM 入门综述 →](../../02-vlm-families/44-vlm-survey/README.md)
