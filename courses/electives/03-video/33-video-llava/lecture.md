# 33 · Video-LLaVA 知识点与原理讲解

## 1. 这课解决什么问题

图像 VLM 与视频 VLM 常各自维护视觉编码器和 projector，导致语言模型无法共享同一套视觉接口；视频还多出时间维度，token 数会随帧数暴涨。Video-LLaVA 的主张是“对齐后再投影”：先把图像、视频等模态在视觉端对齐到统一表示，再让同一个 projector 接到 LLM。本课要回答：共享 projector 为什么必要、帧采样如何选、时间位置编码怎么加、token 预算如何计算，以及图像/视频混合数据为何能互相增强。

## 2. 前置知识

- Transformer 的 token 序列与注意力：输入 $(B,N,D)$，每个 token 是一行向量。
- ViT/CLIP 的 patch embedding：把图像切 patch，经卷积或线性映射成 token。
- 对比学习对齐：用 InfoNCE 把匹配的图文/视频文本对拉近。
- 分类与交叉熵：本课用玩具分类头替代 LLM 生成。
- 序列长度与显存：$N$ 个 token 的自注意力开销大致是 $\mathcal{O}(N^2)$，解码时 KV cache 随 $N$ 线性增长。

## 3. 核心概念与公式

设帧数为 $T$，图像边长 $H$、$W$，patch 边长 $p$，则每帧 patch 数 $P=(H/p)(W/p)$，视觉 token 数 $N_{\mathrm{vis}}=T\cdot P$（每帧保留全部 patch 时）。图像分支为 $N_{\mathrm{img}}=(H/p)(W/p)$。本课为了让图像和视频输出等长，对图像用 $4\times4$、stride=4 的卷积得到 $8\times8=64$ 个 token；对视频每帧用 $8\times8$、stride=8 得到 $4\times4=16$ 个 token，$T=4$ 时共 $4\times16=64$，两个分支都输出 $(B,64,D)$。

时间位置编码为 $e_t=\mathrm{Embedding}(t)$，$t=0,\dots,T-1$，形状 $(T,D)$。视频 token $x_{t,p}$ 加 $e_t$ 后再做归一化；图像不需要时间索引。共享 projector 是 $P(\cdot):\mathbb{R}^{D}\to\mathbb{R}^{D}$，典型结构为 Linear-GELU-Linear，它把视觉 token 映射到语言模型可接收的空间。注意“对齐”发生在投影之前：目标是让不同视觉模态的先验进入可比较空间，而不是只靠一个线性层硬对齐。

Video-LLaVA 的“对齐”更接近 LanguageBind 式的跨模态对比对齐：视觉编码器先在图像/视频/文本对上学习可比较的语义空间，再让 projector 把 token 适配到 LLM。前者通常由对比损失驱动，后者由问答/指令损失驱动，二者不能互相替代。若只训练 projector 而不做视觉端对齐，图像和视频仍可能是两个分布不同的“岛”；若只做对齐而不把 token 投影到 LLM 维度，语言模型也未必读得懂这些向量。

## 4. 模型结构 / 算法流程与数据流

本课 MiniVideoLLaVA 的数据流如下。

图像：$I\in(B,3,32,32)$ → Conv4/4 → $(B,D,8,8)$ → flatten 后转置 → $(B,64,D)$ → LayerNorm。
视频：$V\in(B,T,3,32,32)$ → reshape 成 $(B\cdot T,3,32,32)$ → Conv8/8 → $(B\cdot T,D,4,4)$ → 整理成 $(B,T,16,D)$ → 加帧时间嵌入 $e_t$ → LayerNorm → $(B,64,D)$。

之后两条路径调用同一个 project，输出 $(B,64,D)$，再对 token 维取均值得到 $(B,D)$，接分类头输出 $(B,10)$。

## 5. 训练目标与推理流程

训练用双分支交叉熵 $L=\mathrm{CE}(\mathrm{head}(\mathrm{mean}(\mathrm{proj}(\mathrm{img\_tokens}))),y)+\mathrm{CE}(\mathrm{head}(\mathrm{mean}(\mathrm{proj}(\mathrm{vid\_tokens}))),y)$。同一 batch 中图像和视频共享参数，projector 同时收到两份梯度。推理时先按帧率或固定步长抽帧，编码成 token，裁到上下文预算内，再交给 LLM 或分类头。真实 Video-LLaVA 在图像指令/视频问答数据上训练；本课只有 24,970 参数、8 个 epoch 的分类玩具，得到 image_acc=0.3145、video_acc=0.3008，不能据此推断真实视频理解能力。若迁移到真实 VLM，训练常分阶段：先冻结视觉编码器训练 projector，再解冻部分或全部层做指令微调；学习率、batch 内图像/视频比例与序列长度都会影响收敛。本课两项交叉熵同时回传，是为了让读者直观看到共享 projector 的梯度来自两个分支。

## 6. 关键设计取舍与常见误区

共享 projector 省参数、统一接口，但图像与视频的统计差异会被迫共用一套映射；训练分支多时，梯度比例需要调。视频信息量主要由帧采样和 token 数决定，不是“帧越多越好”：解码、注意力与 KV cache 都受限。时间位置编码只表达顺序，不提供绝对秒数，绝对时间需要另外设计。常见误区：把“共享 projector”等同于完成对齐；忘记帧之间强相关、乱序会破坏语义；以为时间编码可以替代帧采样；只报准确率而不报 token 数与上下文占用。图像/视频混合训练可以让图像数据补足视频数据稀缺的语义，但也会引入任务分布偏差，应分别检查两类验证集。混合训练的比例是隐藏变量：图像样本远多于视频时，模型可能把视频信号当噪声，常见做法是分层采样、对视频上采样或按任务加权。评测也应分开报告图像、视频与混合基准，只看总体平均会掩盖某一模态的退化。

## 7. 与本课机制实验的对应

core.py 的 MiniVideoLLaVA 提供 encode_image、encode_video、project、forward_image、forward_video。run.py 的 make_video 用 torch.roll 把一张 CIFAR 图平移成 4 帧伪视频，evaluate 分别统计图像/视频准确率。固定检查的形状为 img_tokens=$(2,64,64)$、vid_tokens=$(2,64,64)$、img_proj=$(2,64,64)$、vid_proj=$(2,64,64)$、logits=$(2,10)$。可以做的消融：去掉 time_embedding；让两分支使用不同 projector；改变帧数或 patch 大小，观察 64 token 预算与准确率的变化。

## 8. 自测与论文阅读提示

合上论文后，用自己的话回答：为什么图像和视频要共享 projector；帧采样、时间编码、token 预算如何配合；图像/视频混合数据怎样互相增强；长视频的额外难点是什么。阅读论文时重点看“alignment before projection”的定义与对比实验，问自己它和 CLIP 式图文对齐有何差别。原始论文见 arXiv:2311.10122，官方仓库为 PKU-YuanGroup/Video-LLaVA。读完后做一个对照：固定 token 预算，只改帧数，记录分类/问答表现，并把结论限定在实验设置内。读论文时给每个实验列三列：数据混合、帧数/token 预算、评测指标，再检查是否做了匹配控制变量的对照。
