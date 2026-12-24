# 56 · MiniCPM-V 4.5

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes**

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

MiniCPM-V 4.5 从架构、数据和训练配方三方面优化效率，适合研究“小模型、强 OCR、视频压缩”。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

MiniCPM-V 4.5 讨论“如何在架构、数据和训练配方上把高效多模态模型做好”。视频给 token 预算带来新问题：$T$ 帧、每帧 $H\times W$ 图像，token 数是 $T\times(H/p)(W/p)$，直接送 LLM 会爆炸。3D-Resampler 把多帧的时空 patch token 压成固定数量的 query token；它需要空间位置加时间位置，才能区分同一位置在不同帧的变化。README 还问统一 OCR 与知识学习的训练配方、fast/deep thinking 的控制逻辑与成本、相对 2.6 的升级，以及效率指标如何可比。

机制实验用 CIFAR 合成 2 帧视频（原图+水平翻转），把 $2\times64=128$ 个时空 token 压成 16 个 query，再用分类头训练；它验证时空位置与 cross-attention 路径，不验证真实视频理解。

## 2. 前置知识

视频张量 $(B,T,C,H,W)$、逐帧 patch embedding；时间维展平；2D sincos 位置；temporal embedding；Perceiver Resampler；交叉注意力；token 预算；合成数据与真实数据的差别；显存/延迟/吞吐、量化评估。定义：每帧 $X_t\in\mathbb{R}^{N\times D}$；查询 $Q\in\mathbb{R}^{Q\times D}$；注意力输出 $\mathrm{softmax}(QK^\top/\sqrt{d})V$；压缩比 $R=(T\cdot N)/Q$。

## 3. 核心概念与公式

PatchEmbed($4\times4$) 对每帧 $32\times32$ 图像输出 $8\times8=64$ 个 token，所以 $T=2$ 时有 128 个时空 token。空间位置 $P_s$ 是 $8\times8$ 网格的 2D sincos，形状 $(64,D)$；时间位置 $E_t$ 是帧编号的 embedding，形状 $(1,D)$，$t=0,\dots,T-1$（本课 max_frames=2，$t=0,1$）。每帧 token 变为 $X_t+P_s+E_t$；把 $T$ 帧按时间拼接成 $H\in\mathbb{R}^{(T\cdot N)\times D}$，本例 $(128,64)$。注意本课的时间编码是可学习 embedding，不是正弦；它让 attention 知道 token 来自第几帧。

Resampler3D：$Q=\text{grid\_size}^2=16$（grid 4）个可学习 query 加 2D query 位置；$q=\mathrm{LN}(\text{query}+\text{query\_pos})$ 扩展到 $(B,Q,D)$；$kv=\mathrm{LN}(H)$ 为 $(B,T\cdot N,D)$；$out=\mathrm{CrossAttn}(q,kv,kv)$ 得 $(B,Q,D)$；$out=\mathrm{LN}(out)$ 后乘 proj。输出固定 $Q$ 个 token，与帧数/分辨率解耦（在 query 数量固定时）；但注意：随着 $T$ 增大，kv 的序列更长，注意力的计算与显存仍随 $T\cdot N$ 增长，压缩只降低下游 LLM 的 token 数，不是让编码端变成常数成本。压缩比 $R=(T\cdot N)/Q$；本课 $128/16=8$。

为什么要时间位置？如果只把帧 token 混在一起，模型不知道同一空间坐标的 token 来自第几帧，无法表示运动/变化；但仅加 embedding、不做时序建模也不等于理解运动。帧顺序打乱会改变 $E_t$ 与内容的对应关系，模型看到的时间结构变了；本课没有做帧顺序鲁棒性实验，但这是自然的消融。

## 4. 模型结构 / 算法流程与数据流

MiniCPMV45：videos $(B,T,3,32,32)$ $\to$ reshape 成 $(B\cdot T,3,32,32)$ $\to$ PatchEmbed 得 $(B\cdot T,64,D)$ $\to$ view 为 $(B,T,64,D)$ $\to$ 加 spatial_pos $(1,1,64,D)$ $\to$ 加 temporal_embed(times) $(1,T,1,D)$ $\to$ reshape $(B,T\cdot64,D)$ $\to$ Resampler3D $(B,Q,D)$ $\to$ 对 $Q$ 求平均 $\to$ LayerNorm $\to$ Linear$(D,10)$。本课 $Q=16$，$D=64$，参数 26,186。

数据流中的关键：`run.py` 用 torch.stack([images, flip(images,dims=[3])],dim=1) 构造两帧，标签不变；2 帧只是同一图的空间翻转，没有真实运动，因此“视频”只是形状接口；测试集同样构造。真实模型用更长的帧采样、真实视频数据、SigLIP2 视觉编码器等（课程材料所列）。

## 5. 训练目标与推理流程

本课用交叉熵，batch=64，AdamW lr=2e-3，weight_decay=1e-4，8 epochs；结果（本地 results.md）：test_acc=0.3457，test_loss=1.7779，耗时 16.38s；压缩率 $128\to16$，参数 26,186。准确率不高，原因是数据只有 2048 张 CIFAR、两帧仅为空间翻转、没有真实时序。

真实 MiniCPM-V 4.5 的推理包括：视频抽帧与分辨率处理 $\to$ 视觉编码 $\to$ 3D-Resampler 压缩 $\to$ 与文本 token 拼接 $\to$ LLM 生成；fast/deep thinking 控制推理时是否或多久生成思考内容，deep 通常用更多 token、更高延迟换质量，具体触发与预算要看论文/官方实现。效率比较应固定帧数、分辨率、采样策略、batch、精度（bf16/int4/GGUF）与输出长度，同时报告显存和延迟/吞吐；不能用不同设置的单次数字比较。

## 6. 关键设计取舍与常见误区

第一，3D-Resampler 的“3D”主要体现在时空 token 的联合 query 交叉注意力与时间位置，不是简单的 2D Resampler 加一个池化。它的收益是固定输出预算，但压缩到 Q 后，每帧可保留的信息随 T 增加而摊薄；帧数越多、Q 越少，细粒度时空信息损失越大。压缩率与信息损失需要按任务权衡。

第二，输出 token 固定不等于编码成本固定。KV 长度随 $T\cdot N$ 增长，Resampler 的交叉注意力要读所有时空 token；如果只看 LLM 上下文成本，会低估编码端成本。优化还要考虑视觉编码器、帧采样与 batch。

第三，时间 embedding 只是必要条件，不是充分条件。合成翻转视频无法验证运动理解；要验证 3D-Resampler，需要真实视频、打乱帧顺序、改变帧率等对照，并检查模型是否真的利用了时间信息（例如比较帧顺序打乱后的答案）。此外，真实的 3D-Resampler 输出会携带可供 LLM 使用的位置/时间结构，若直接把 Q 个 token 平均，就丢掉了 query 之间的差异；本课的平均池化只是分类接口，不能替代真实接口。

第四，fast/deep thinking 是推理预算控制，不是模型能力指标。deep 可能提升复杂任务表现，但增加延迟与显存；比较时应报告两种模式的输出长度、延迟与准确率，不能只报 best-of。

第五，效率指标要公平。量化（如 int4/GGUF）可能降低显存、提升吞吐，但也可能损伤 OCR 等细粒度能力；应同时报告质量，固定硬件、精度、分辨率、帧数与生成长度，并说明是否包含预处理与 warmup。效率报告最好拆成视觉编码、resampler 与 LLM prefill/decode 三段，才能定位瓶颈；本课的 34.57% 不是 4.5 的能力体现。

## 7. 与本课机制实验的对应

函数/模块：sincos_2d 生成 $8\times8$ 空间位置与 $4\times4$ query 位置；PatchEmbed 逐帧出 token；Resampler3D 把 $T\cdot N$ 个 token 压成 $Q$ 个；MiniCPMV45 加空间/时间位置并串起分类头。`run.py` 的 evaluate 量 loss/acc，main 构造合成 2 帧视频并训练 8 epochs。

结果（本地 results.md）：params=26,186；queries=16；压缩 $128\to16$；最终 test_acc=0.3457，test_loss=1.7779。可做消融：$T=1/2/4$（改 max_frames）、$Q=4/16/64$、去掉 temporal embedding、打乱帧顺序、比较真实视频数据与翻转合成数据；观察 token 数与精度/时延的曲线。

## 8. 自测与论文阅读提示

自测：1）3D-Resampler 相比 2D Perceiver Resampler 多了什么？2）为什么需要 temporal embedding？3）token 压缩率与信息损失如何权衡？4）6 帧 $\times$ $448\times448$ 压到 64 token 为什么降低 LLM 成本、又不代表全链路成本降低？5）帧顺序打乱会怎样？6）在 5090 上怎样公平比较 bf16 与 int4？

阅读论文时先看 3D-Resampler 的结构图与公式，再看视频数据/帧采样、统一 OCR 与知识的数据配方、fast/deep thinking 的控制策略；最后看效率评测设置（硬件、精度、分辨率、帧数）及相对 2.6 的变更。论文中的数值请核对原文。论文页面：https://arxiv.org/abs/2509.18154

## 原始论文

- **标题**：MiniCPM-V 4.5: Cooking Efficient MLLMs via Architecture, Data, and Training Recipes
- **作者**：Tianyu Yu 等（MiniCPM-V Team / OpenBMB）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2509.18154](https://arxiv.org/abs/2509.18154)
- **PDF**：[arxiv.org/pdf/2509.18154](https://arxiv.org/pdf/2509.18154)

## 官方资源

- [官方代码（OpenBMB/MiniCPM-V）](https://github.com/OpenBMB/MiniCPM-V)
- [官方权重（MiniCPM-V 4.5）](https://huggingface.co/openbmb/MiniCPM-V-4_5)

## 学习仓库与补充资料

- [MiniCPM-V 官方 README](https://github.com/OpenBMB/MiniCPM-V)
- [MiniCPM-V 官方模型卡](https://huggingface.co/openbmb/MiniCPM-V-4_5)

## 读完要能回答

1. 3D-Resampler 如何压缩视频 token？压缩率与信息损失如何权衡？
2. 统一 OCR 和知识学习的数据配方是什么？
3. fast/deep thinking 的控制逻辑与推理成本是什么？
4. MiniCPM-V 4.5 相对 2.6 的主要升级在哪里？
5. 效率指标应该怎样报告才有可比性？

## 机制实验（本地可跑）

本地运行 MiniCPM-V-4_5，测试视频高帧率理解和长文档 OCR；比较 bf16 与 int4/GGUF 的显存、吞吐和回答质量。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：55 · MiniCPM-V](../55-minicpm-v/README.md) · [下一站：57 · DeepSeek-VL →](../57-deepseek-vl/README.md)
