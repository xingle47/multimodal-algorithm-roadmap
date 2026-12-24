# 55 · MiniCPM-V

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**MiniCPM-V: A GPT-4V Level MLLM on Your Phone**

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

MiniCPM-V 关注端侧和高效多模态理解，适合研究小参数模型如何做高分辨率图像、视频和 OCR。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

MiniCPM-V 的目标之一是端侧高效多模态理解：在手机等有限内存/算力设备上处理高分辨率图像、OCR、多图与视频。高分辨率图像经视觉编码器会产生大量 patch token，而语言模型的上下文与显存有限；MiniCPM-V 早期版本使用 SigLIP 视觉编码器加 Perceiver Resampler，把大量视觉 token 压缩成固定数量（如 64）的 query token。要回答：小参数模型如何做高分辨率；自适应视觉编码与 token 压缩的取舍；端侧部署看哪些指标；OCR/多图/视频各自依赖什么设计；8B 级与 72B 模型的能力边界在哪里。

机制实验用一个小 CNN 和一层 cross-attention 重现 resampler 接口，并比较 query 数 4、16、64 的效果：数据仍是 $32\times32$ CIFAR，不能直接验证高分辨率 OCR，只验证“用 query 压缩视觉 token”的机制。

## 2. 前置知识

patch embedding、ViT 的 token 序列；注意力/交叉注意力；query、key、value 的形状；Perceiver Resampler/Q-Former 的角色；2D 位置编码；分辨率与 token 数关系；量化、显存、延迟、吞吐等部署指标；CIFAR 分类与过拟合。定义：图像 token $X\in\mathbb{R}^{N\times D}$，query $Q\in\mathbb{R}^{Q\times D}$，交叉注意力输出 $O=\mathrm{softmax}(QK^\top/\sqrt{d_k})V$，其中 $K,V$ 来自图像 token。$Q$ 通常远小于 $N$。

## 3. 核心概念与公式

PatchEmbed 用 $4\times4$、stride 4 卷积，把 $32\times32$ 图像变成 $8\times8=64$ 个 $D$ 维 token $X$。Resampler 有 $Q$ 个可学习 query（本课 $Q=\text{grid\_size}^2$：$2\to4$、$4\to16$、$8\to64$），以及 query 位置和图像位置。

本课 $\text{sincos\_2d}(H,W,D)$：行、列坐标分别归一化到 $[0,1]$；$D$ 分成两半，每半再分 sin/cos。与 V2PE 类似：行坐标 $y_i=i/(H-1)$，列坐标 $x_j=j/(W-1)$，频率 $\omega_k=10000^{-2k/(D/2)}$；每一轴的一半维度中，偶数维 sin、奇数维 cos；$x$ 与 $y$ 拼接得 $(N,D)$。对 query 的网格用 $\text{grid\_size}\times\text{grid\_size}$，对图像用 $8\times8$。

Resampler 前向（以代码为准）：$q=\mathrm{LN}(\text{query}+\text{query\_pos})$，重复到 batch，形状 $(B,Q,D)$；$kv=\mathrm{LN}(\text{image\_tokens}+\text{image\_pos})$，形状 $(B,N,D)$；$out=\mathrm{MultiheadAttention}(q,kv,kv)$，形状 $(B,Q,D)$；$out=\mathrm{LN}(out)$；最后乘可学习投影矩阵 proj，得 $(B,Q,D)$。输出 token 数与图像 token 数 $N$ 无关，只由 $Q$ 决定；这就是压缩的关键。代价是：query 数量太少会丢细节，太多则失去压缩意义。

压缩比可以写成 $R=N/Q$：本课 $N=64$，$Q=4/16/64$ 时分别是 16、4、1。真实模型把 $Q$ 个 token 交给 LLM，视觉 token 数量固定，从而限制上下文、显存和 prefill 计算；但视觉编码器和 resampler 仍需处理原分辨率，且 $Q$ 固定意味着分辨率越高，每个 query 承载的信息越多、越容易丢细节。

## 4. 模型结构 / 算法流程与数据流

MiniCPMV：PatchEmbed $\to$ PerceiverResampler(grid_size) $\to$ 对 $Q$ 个 query 求平均 $\to$ LayerNorm $\to$ Linear$(D,10)$。输入 $(B,3,32,32)$；PatchEmbed 输出 $(B,64,64)$；image_pos 形状 $(64,64)$，query_pos 形状 $(Q,64)$。`run.py` 分别训练 grid_size=2、4、8 三个模型，每个 8 epochs，batch=64，AdamW lr=2e-3，weight_decay=1e-4，随机种子固定，数据 2048 训练 / 512 测试。

注意：本课在 resampler 后对所有 query 取平均，用分类头输出；真实 MiniCPM-V 则把 Q 个视觉 token 接入 LLM 的序列，让语言模型逐 token 生成回答。平均池化是 toy 分类接口；若把本课做法直接套到 VLM，会丢失 query 之间的差异和位置，也不保留给 LLM 的 token 结构。

## 5. 训练目标与推理流程

本课用交叉熵，结果（本地 results.md）：query=4（grid 2）参数 25,290，test_acc=0.4023；query=16（grid 4）参数 26,058，test_acc=0.3477；query=64（grid 8）参数 29,130，test_acc=0.3379。更多 query 并未带来更高准确率，反而略低。合理的解释是：CIFAR 数据小（2048 张），query 少形成了更强的信息瓶颈/正则化，且 query 位置与输出头容量也随之变化；不能由此推出“真实高分辨率 OCR 也应该少 query”。

真实 MiniCPM-V 用更大的视觉编码器（课程材料提到 SigLIP）、更多数据与更高分辨率，需要足够 query 保留 OCR 与细节；它还会结合自适应视觉编码（按图像/任务分配视觉 token）、量化（如 int4/GGUF）等来适配端侧。推理流程通常包括：图像预处理与分辨率/分块选择 $\to$ 视觉编码 $\to$ resampler 压缩 $\to$ 拼接文本 token $\to$ LLM 生成；端侧部署需同时记录显存峰值、首 token 延迟、吞吐、功耗以及量化前后质量。

## 6. 关键设计取舍与常见误区

第一，“query 越多越好”不成立，也不等同“越少越好”。$Q$ 控制信息瓶颈和下游上下文成本；在小数据上少 query 可能因正则化更好看，但在高分辨率 OCR/细粒度任务上过少会丢失文字细节。正确做法是在目标任务上按质量—显存—延迟曲线选 $Q$。

第二，Resampler 不是简单的 token 丢弃或池化。它通过可学习的 query 和交叉注意力选择/汇总视觉信息，经过训练后不同 query 可关注不同区域或语义；本课只用一层 cross-attention，官方可能有多层/residual 等结构差异，不能把本课结构当成官方完整实现。

第三，位置信息不可忽略。Resampler 本身没有卷积，若 query 和图像 token 都不加位置，行列结构会丢失；本课同时给 query 和 image token 加 2D sincos，官方 resampler 也使用 2D 位置编码。位置编码让 attention 能区分“左上”和“右下”的 patch。

第四，小模型的能力边界要诚实。端侧模型在 OCR、文档、轻量多图任务上可以通过高分辨率与好数据做得不错，但开放世界知识、复杂推理、长上下文通常弱于更大模型；比较 8B 级与 72B 级要看同一任务、同一评测协议与推理预算，不能只凭参数量或个别样例下结论。本课没有实现自适应视觉编码、视频 3D-Resampler 和量化部署。

第五，部署指标要统一。显存、延迟、吞吐受 batch、分辨率、输出长度、量化方式、硬件与预热影响；比较时必须固定这些变量，并区分 prefill 与 decode。不要用单次计时或不同配置的数字下结论。

## 7. 与本课机制实验的对应

函数/模块：sincos_2d 生成 query 和图像的 2D 位置；PatchEmbed 输出 64 个视觉 token；PerceiverResampler 的 query/ln_q/ln_kv/attn/ln_post/proj 实现压缩；MiniCPMV 串联并分类。`run.py` 的 train_one 对每个 grid_size 训练 8 epochs，evaluate 输出 loss/acc，main 汇总三种 $Q$。

结果（本地 results.md）：$Q=4/16/64$ 的参数量为 25,290/26,058/29,130，test_acc=0.4023/0.3477/0.3379。注意第一次训练包含 CUDA 初始化，15.70s 与后续约 0.8s 不能直接比较速度。可做消融：改变 query 位置/图像位置是否加、改变 $Q$ 与分辨率、冻结视觉编码器、比较平均池化 vs 保留 query 接分类/LLM。

## 8. 自测与论文阅读提示

自测：1）Perceiver Resampler 用 query 从图像取了什么？2）query 数越多准确率一定越高吗？为什么？3）2D sincos 对 resampler 有什么帮助？4）高分辨率下视觉 token 数与显存如何权衡？5）MiniCPM-V 为什么适合手机端？6）本课 resampler 与 Q-Former、Qwen-VL adapter 有何相似之处？

阅读论文时先看整体架构（视觉编码器、resampler、LLM）与 token 预算，再看高分辨率/自适应编码、OCR 与多图/视频支持所需的数据和训练阶段；最后看端侧部署与量化实验。注意论文中的评测和本课 CIFAR 实验不可比。论文页面：https://arxiv.org/abs/2408.01800

## 原始论文

- **标题**：MiniCPM-V: A GPT-4V Level MLLM on Your Phone
- **作者**：Tianyu Yu, Yuan Yao 等（OpenBMB / 清华大学等）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2408.01800](https://arxiv.org/abs/2408.01800)
- **PDF**：[arxiv.org/pdf/2408.01800](https://arxiv.org/pdf/2408.01800)

## 官方资源

- [官方代码（OpenBMB/MiniCPM-V）](https://github.com/OpenBMB/MiniCPM-V)
- [官方权重（MiniCPM-V 2.6）](https://huggingface.co/openbmb/MiniCPM-V-2_6)

## 学习仓库与补充资料

- [MiniCPM-V 官方 README 与模型列表](https://github.com/OpenBMB/MiniCPM-V)
- [MiniCPM-V 的量化/端侧部署说明](https://github.com/OpenBMB/MiniCPM-V)

## 读完要能回答

1. MiniCPM-V 如何在较小参数下处理高分辨率图像？
2. 自适应视觉编码和 token 压缩的取舍是什么？
3. 端侧部署需要关注哪些指标：显存、延迟、功耗？
4. MiniCPM-V 的 OCR/多图/视频能力分别依赖什么设计？
5. 8B 级 VLM 在 5090 上与 72B 模型的能力边界在哪？

## 机制实验（本地可跑）

在 5090 上运行 MiniCPM-V-2_6 的 int4 版本，测试多图、视频和 OCR；记录显存与延迟，并与 Qwen2.5-VL-7B 做 20 条样本对比。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：54 · GLM-4.1V / GLM-4.5V](../54-glm-4.1v-4.5v/README.md) · [下一站：56 · MiniCPM-V 4.5 →](../56-minicpm-v-4.5/README.md)
