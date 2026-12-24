# 32 · 视频时序建模：Tubelet、时空 Attention、VideoMAE

> V · 视频（选修）　｜　选修　｜　主论文：**VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training**

> **提示**：先用合成运动视频验证时序结构，再上真实视频；不要只看单帧准确率。

## 先修

08 · 视觉自监督：对比学习与掩码建模、07 · ViT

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

视频不是“多帧图像分类”。时间因果、运动、长短期依赖、采样 FPS 和 token 数都决定模型能不能看懂“发生了什么”。VideoMAE 的 tube masking 也是理解视频自监督和高压缩率预训练的入口。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

视频理解不是“把每一帧当独立图像分类”：模型要知道物体怎么动、动作的先后、长短期依赖，还要在有限算力下处理大量时空 token。本课围绕三个机制：tubelet 嵌入（把连续若干帧的局部 patch 当成一个 3D token）、时空注意力（joint、divided、factorized 等不同分解方式的成本/效果）、VideoMAE 的 tube masking（沿整个时间轴遮住同一空间区域，迫使模型利用时间信息）。机制实验用合成的“移动小方块/方向/速度”视频，对比帧平均、时间卷积、joint attention、divided attention 四种时序聚合，并做 mask ratio 消融；还实现一个简化 VideoMAE，检查 masked reconstruction 与线性探针。

## 2. 前置知识

需要 ViT：把图像切成 patch、线性/卷积 patch embedding、位置编码、多头自注意力；需要 MAE：随机 mask token、只编码可见 token、解码器重建被 mask 像素、loss 只算 masked 位置；需要 Transformer 的 $Q/K/V$ 形状和 $\mathcal{O}(N^2)$ 注意力复杂度；需要 3D 卷积和 1D 时间卷积的直觉；需要理解分类交叉熵、MSE 和线性探针。还应知道视频的基本维度 $(B,C,T,H,W)$ 及帧率、采样帧数的含义。

## 3. 核心概念与公式

视频 $X\in\mathbb{R}^{B\times C\times T\times H\times W}$。tubelet 嵌入用一个 3D 卷积，kernel 和 stride 都是 $(K_T,P_S,P_S)$，得到 token 数

$$
N=(T/K_T)\cdot(H/P_S)\cdot(W/P_S),
$$

每个 token 的维度是 $C\cdot K_T\cdot P_S^2$。实验常量：$T=6$、$H=W=16$、$C=1$、$K_T=2$、$P_S=4$，因此时间组 $\mathrm{TG}=3$、每帧空间 patch 数 $P=16$、$N=3\times16=48$、$\mathrm{PATCH\_DIM}=2\times4\times4=32$。位置编码分两部分：空间位置（16 个 patch）在时间上共享，时间位置（3 个时间组）在空间上共享；`add_st_positions` 把 $(B,\mathrm{TG}\times P,D)$ reshape 成 $(B,\mathrm{TG},P,D)$，再加 `spatial` 和 `temporal`。

注意力关注全部 $N$ 个 token 时，分数矩阵是 $(B,H,N,N)$，复杂度 $\mathcal{O}(N^2D)$。divided space-time attention 把注意力拆成时间注意力和空间注意力：先在每个空间 patch 的 $\mathrm{TG}$ 个时间 token 之间做注意力（复杂度约 $\mathcal{O}(\mathrm{TG}^2\cdot P)$），再在每个时间组的 $P$ 个空间 patch 之间做注意力（约 $\mathcal{O}(P^2\cdot\mathrm{TG})$）；总自由度仍覆盖时空，但避免了同时对所有 $(\mathrm{TG}\cdot P)^2$ 对计算。ViViT 还讨论 factorized 等变体，用更多分解降低计算。帧平均基线则对每个空间 patch 在时间上取平均：

$$
\bar{x}_p=\frac{1}{T}\sum_t x_{t,p},
$$

这能保留“有没有物体”，却丢掉了方向、速度和顺序；时间卷积在时间轴使用局部核（如 kernel=3），能建模短程运动；注意力可以建模更长程的时空关系。

VideoMAE 的 tube masking：先在空间上随机选一部分 tube（同一空间 patch 跨所有时间组），整条 tube 的所有时间 token 一起遮掉；只把可见 token 送给 encoder，decoder 在完整序列上重建被 mask 的像素块，损失只在被 mask 位置计算：

$$
L=\frac{1}{|M|}\sum_{i\in M}\|\hat{x}_i-x_i\|^2.
$$

为什么用 tube 而不是随机帧：如果只遮某些帧，模型可从相邻帧的同一空间位置直接“抄”到内容，几乎不需要时间推理；tube masking 让同一空间位置在所有帧都不可见，模型必须利用其他空间位置和时间上下文，才能重建被遮的时空块。这与视频的高冗余、高压缩率特性配合，使 MAE 在高 mask ratio 下仍能学到运动/对应关系。

## 4. 模型结构 / 算法流程与数据流

`make_video_dataset` 生成 $(N,1,6,16,16)$ 的视频：$3\times3$ 小方块按 4 个方向、2 个速度移动，标签是方向$\times$速度的 8 类；帧上加高斯噪声。`patchify` 把视频变成 $(B,48,32)$ 的 tubelet 像素块。`FrameAverageClassifier` 用逐帧 2D patch 卷积，加时空位置编码，在时间维 mean，再分类；`TemporalConvClassifier` 逐帧 patch 后沿时间做 `Conv1d`（kernel=3），再 mean；`JointAttentionClassifier` 用 `Conv3d` tubelet 嵌入，`AttentionBlock` 两次，对全部 48 个 token 做联合注意力，最后 mean；`DividedAttentionClassifier` 先做 temporal attention（每个空间 patch 的 3 个时间组），再做 spatial attention（每个时间组的 16 个 patch）。`AttentionBlock` 是 pre-norm 自注意力 + FFN，输入输出 $(B,N,D)$；`MaskedAutoencoder` 用线性层嵌入 tubelet，只编码可见 token，用 mask_token 填充完整序列，再由一层 Transformer decoder 重建像素块，`head` 输出 $\mathrm{PATCH\_DIM}$；`features` 对完整视频编码后均池化；`linear_probe_accuracy` 在冻结特征上训练线性分类器。

## 5. 训练目标与推理流程

四个分类器用监督交叉熵训练；结果：`frame_avg` 参数 5,160、测试准确率 0.1328；`temporal_conv` 参数 8,264、0.9062；`joint_attn` 参数 18,920、0.9688；`divided_attn` 参数 18,920、1.0000。帧平均几乎不能区分方向/速度，时间卷积能显著提升，注意力进一步提升；在这个 toy 任务上 divided attention 与 joint attention 参数相同，但 divided 的注意力计算更省，结果在这组设置下不差于 joint。MAE 训练后按 mask ratio 评估：0.25 时保留 12 个 tube、`recon_mse=0.0556`、`linear_probe_acc=0.1484`；0.50 时保留 8 个、0.0564、0.1641；0.75 时保留 4 个、0.0575、0.1719。mask 越多，重建误差略升，但线性探针在本 toy 上反而略升；线性探针准确率整体很低，说明小模型/少数据的 MAE 尚未学出好的动作特征，不能把 toy mask ratio 趋势当作通用规律。`masked_recon_mse` 用固定随机种子，保证不同模型/配置的 mask 可比。

VideoMAE 的推理/评估通常是：预训练 stage 用高 mask ratio 做重建；下游 stage 冻结 encoder 做线性探针，或微调整个模型做分类/检测/定位。`features` 不 mask 地编码全视频，输出时间-空间均值池化后的 (B,D) 特征；线性探针只训练一个线性头。官方 VideoMAE 在真实视频上做预训练后再迁移，本课只验证 tube 嵌入、masking 和重建链路。

## 6. 关键设计取舍与常见误区

第一，tubelet 把时间局部块压成一个 token，减少 token 数、让 3D 卷积直接看到短程运动；代价是时间分辨率降到 $K_T$ 的粒度，快速动作可能被平均掉。第二，joint attention 能建模任意时空 token 对，但复杂度 $\mathcal{O}(N^2)$；divided/factorized 用分解降低复杂度，便于长视频和高分辨率，但可能损失细粒度的空间-时间联合交互；选型要看数据和算力。第三，帧平均是强基线但会破坏顺序信息，不能因为它“简单”就忽略方向/速度；时间卷积能抓局部运动，但感受野受 kernel 限制。第四，视频 MAE 的 tube masking 与图像 MAE 的随机 patch masking 不同：图像没有时间冗余，而视频若随机遮帧会留下捷径；tube 让同一空间位置在整个时间跨度不可见，逼模型利用时空上下文。第五，mask ratio 不是越大越好：太高会让重建任务欠定、太低会让任务太易；重建难度和编码器容量要平衡。第六，帧采样率/帧数决定时间感受野与 token 量：采样太稀会漏掉快动作，采样太密则 N 增大、成本上升；帧数增加并不自动带来更好理解。第七，SlowFast 的双路径分别用低帧率高分辨率（空间细节）和高帧率低分辨率（运动细节），体现时间/空间分辨率的权衡（本课未实现，但它是理解视频建模的对照）。第八，分类、检测、时序定位的评价不同：分类看 top-1，检测看 mAP，定位看时间 IoU；误差分析也要区分静态外观、运动方向、遮挡和镜头切换。第九，本课合成视频、小模型和线性探针只验证机制，不是 VideoMAE 论文的复现，也不应宣称 SOTA。

## 7. 与本课机制实验的对应

`patchify` 实现 tubelet 切分；`add_st_positions` 实现空间/时间位置编码；`AttentionBlock` 是时空注意力的基本单元；四个 `*Classifier` 对应帧平均、时间卷积、joint 和 divided 四种聚合；`MaskedAutoencoder` 实现 tube masking、只编码可见 token、mask token 重建；`masked_recon_mse` 和 `linear_probe_accuracy` 分别评估重建和冻结特征。`impl/results.md` 的结果：train video=$(512,1,6,16,16)$、labels=$(512,)$、classes=8、`patches_per_frame_group=16`；四个分类器的参数/准确率分别为 frame_avg 5,160/0.1328、temporal_conv 8,264/0.9062、joint_attn 18,920/0.9688、divided_attn 18,920/1.0000；mask_ratio 0.25/0.50/0.75 时 kept_tubes 分别为 12/8/4，recon_mse=0.0556/0.0564/0.0575，linear_probe_acc=0.1484/0.1641/0.1719。这些数字验证了“帧平均会丢时序、时间卷积和注意力能利用运动、tube 越多重建越容易但探针不必然更好”；与论文差异见 `impl/README.md`：这里是合成视频和最小实验，模型、数据、训练远小于 VideoMAE，不能当作论文复现或 SOTA。

## 8. 自测与论文阅读提示

合上讲义回答 README 的六个问题：3D patch/tubelet 比逐帧 2D patch 多了什么时间信息；joint、divided、factorized attention 的成本差异；视频 MAE 为什么需要 tube masking、随机帧和时空块 mask 的区别；帧采样率/帧数和时间感受野的权衡；SlowFast 双路径分别关注什么；视频分类/检测/时序定位的指标和误差分析差异。阅读《VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training》（arXiv:2203.12602），重点看 tube masking、极端 mask ratio、数据效率与重建目标；再读 TimeSformer（arXiv:2102.05095）、ViViT（arXiv:2103.15691）、Video Swin（arXiv:2106.13230）和 SlowFast（arXiv:1812.03982）理解时空注意力的不同分解。建议做三个消融：把 tube masking 换成随机帧 mask，比较重建与线性探针；改变 tubelet 的 $K_T/P_S$；在测试时改变采样帧数，观察方向/速度分类的变化。自测时请能写出 `patchify` 的形状变换，并解释为什么 `masked_recon_mse` 要固定 mask 随机种子。

## 原始论文

- **标题**：VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training
- **作者**：Zhan Tong, Yibing Song, Jue Wang, Limin Wang
- **发表**：NeurIPS 2022（2022）
- **arXiv**：[abs/2203.12602](https://arxiv.org/abs/2203.12602)
- **PDF**：[arxiv.org/pdf/2203.12602](https://arxiv.org/pdf/2203.12602)

## 扩展论文

- [Is Space-Time Attention All You Need for Video Understanding? (2102.05095)](https://arxiv.org/abs/2102.05095)
- [ViViT: A Video Vision Transformer (2103.15691)](https://arxiv.org/abs/2103.15691)
- [Video Swin Transformer (2106.13230)](https://arxiv.org/abs/2106.13230)
- [SlowFast Networks for Video Recognition (1812.03982)](https://arxiv.org/abs/1812.03982)
- [VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking (2303.16727)](https://arxiv.org/abs/2303.16727)

## 官方资源

- [VideoMAE 官方仓库](https://github.com/MCG-NJU/VideoMAE)
- [Hugging Face VideoMAE 文档](https://huggingface.co/docs/transformers/model_doc/videomae)

## 学习仓库与补充资料

- [TimeSformer 官方仓库](https://github.com/facebookresearch/TimeSformer)
- [PyTorchVideo](https://github.com/facebookresearch/pytorchvideo)
- [Hugging Face Video Classification 教程](https://huggingface.co/docs/transformers/tasks/video_classification)

## 读完要能回答

1. 3D patch/tubelet 相比逐帧 2D patch 多了什么时间信息？
2. joint space-time attention、divided space-time attention、factorized attention 的成本有什么不同？
3. 视频 MAE 为什么需要 tube masking？随机帧和时空块 mask 有什么区别？
4. 帧采样率/帧数和时间感受野如何权衡？
5. SlowFast 的双路径分别关注什么？
6. 视频分类/检测/时序定位的指标和误差分析有什么不同？

## 机制实验（本地可跑）

实现 tubelet embedding、帧/时间位置编码、时空 attention 和 mask reconstruction loss；用合成的“移动小方块/方向/速度”视频，对比帧平均、时间卷积、joint attention、divided attention 四种时序聚合对动作分类的影响，并做 mask ratio 消融。

## 真实任务（作品集）

用 VideoMAE-small 在 UCF101 的小子集或自己的短片段上线性 probe/微调，比较 4/8/16 帧采样和不同分辨率；报告 top-1、显存、每秒处理帧数，并分析慢动作/遮挡/镜头切换失败。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：31 · Qwen2.5-Omni](../../02-audio/31-qwen2.5-omni/README.md) · [下一站：33 · Video-LLaVA →](../33-video-llava/README.md)
