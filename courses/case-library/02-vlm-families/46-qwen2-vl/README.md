# 46 · Qwen2-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution**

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

Qwen2-VL 的 dynamic resolution 和 M-RoPE 是后续 Qwen-VL 系列的基础，也代表了“任意分辨率”这条路线。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

Qwen2-VL 的两个关键词是“任意分辨率”和“M-RoPE”。前者让不同长宽比的图像产生动态数量的视觉 token，后者把位置编码从一维标量扩展成时间、高度、宽度三个坐标。两者合起来，模型才能既看清小字，又理解图像/视频中的空间与时间关系。

## 1. 这课解决什么问题

固定分辨率的 VLM 通常把图像缩放到 $224\times 224$ 或 $448\times 448$，再切成固定数量的 patch。这会带来两个问题：长宽比被改变，细长文档或宽屏截图被压扁；小字和小物体在缩放中丢失。另一种做法是把高分辨率图切成多个固定大小的 tile，再分别编码，但 tile 边界会割裂内容，token 数也随 tile 数增长。

Qwen2-VL 采用 Naive Dynamic Resolution：图像按原始长宽比缩放到 patch 大小的整数倍，直接产生与分辨率成正比的视觉 token，不再强制固定尺寸或切 tile。位置编码则用 M-RoPE：把每个 token 的位置写成 $(t,h,w)$，分别编码时间、行、列。这样图像 patch 保留二维空间，视频帧还能带时间轴。读完后应能解释动态分辨率怎样产生动态 token、M-RoPE 如何编码文本/图像/视频、Naive Dynamic Resolution 相比固定切图的优劣、视频如何抽帧与限制 token，以及动态 token 数对显存和吞吐的影响。

## 2. 前置知识

需要理解 ViT 的 patch 化、自注意力、位置编码和 RoPE。RoPE 的核心是把位置 $p$ 变成旋转角度，对 $Q/K$ 的成对维度做旋转；注意力分数因此依赖相对位置。还要知道图像 patch 数 $N=(H/p)(W/p)$，以及注意力复杂度 $\mathcal{O}(N^2)$、KV cache 随序列长度增长。视频部分需要知道帧、帧率、时间戳和抽帧。

本课实现把 LLM 换成分类头，因此重点是 M-RoPE 的数学和形状：$Q/K$ 的形状是 $(B,H,N,D)$，positions 是 $(B,N,3)$，$\mathrm{head\_dim}$ 被切成三段。读者还应理解“动态分辨率”是预处理和视觉编码器的事，“M-RoPE”是语言模型注意力的事，两者不是同一个模块。

## 3. 核心概念与公式

**RoPE 回顾。** 对位置 $p$ 和维度对 $(2i,2i+1)$，旋转角 $\theta_i=p\cdot\omega_i$，$\omega_i=1/\mathrm{base}^{2i/d}$。把向量写成两半，旋转可写成

$$
x' = x\cdot\cos(\theta) + \mathrm{rotate\_half}(x)\cdot\sin(\theta)
$$

其中 $\mathrm{rotate\_half}$ 把后半维取负放到前面、前半维放到后面。$Q$ 和 $K$ 都旋转后做点积，点积只依赖相对位置差。$V$ 不旋转。

**M-RoPE。** 把 $\mathrm{head\_dim}$ 切成三段，分别对应时间 $t$、高度 $h$、宽度 $w$。每段用自己的坐标生成 $\cos/\sin$，再对该段做旋转。本课 $\mathrm{head\_dim}=64$，$\mathrm{sections}=(16,24,24)$，三段长度之和为 64；时间段的频率、行段的频率、列段的频率各自独立。图像 token 的时间坐标恒为 0，行/列坐标随 $4\times4$ patch 网格变化；视频 token 的时间坐标随帧递增；文本 token 的三轴坐标通常取同一个位置索引。这样，注意力分数同时依赖 $\Delta t$、$\Delta h$、$\Delta w$，而不是只依赖一个一维距离。

**动态分辨率。** 设 patch 边长为 $p$，图像高 $H$、宽 $W$，缩放后 $H'$、$W'$ 是 $p$ 的整数倍，则视觉 token 数约为 $(H'/p)(W'/p)$。若再用 $2\times2$ 相邻 token 合并，token 数降为约四分之一。与固定切图相比，动态分辨率保留原始长宽比，不需要把图像拆成多个 tile；代价是 token 数随图像大小变化，batch 内需要 padding 或变长处理，显存和延迟不再固定。

**视频。** 视频可以看成 $T$ 帧图像：每帧独立编码，时间坐标 $t$ 取帧序号或时间戳，空间坐标 $h/w$ 取 patch 网格。总视觉 token 数约为 $T$ 乘以每帧 token 数，因此必须抽帧、限制最大帧数或限制总 token 数；否则注意力和 KV cache 会迅速膨胀。抽帧策略决定“看多少时间信息”，分辨率决定“看多细”，两者共同决定成本。

**成本模型。** 视觉 token 数为 $N$ 时，自注意力约 $\mathcal{O}(N^2)$，prefill 的 KV cache 约 $\mathcal{O}(N)$，解码时每步还要读 cache。$N$ 翻倍，注意力计算约四倍，显存和延迟也上升。因此动态分辨率不是“越大越好”，而是要在 OCR/小目标收益与上下文预算之间取舍。

## 4. 模型结构 / 算法流程与数据流

本课 `impl/core.py` 的数据流：

$(B,3,32,32)$ $\to$ `PatchEmbed`（$8\times8$ 卷积）$\to$ $(B,16,128)$

$\to$ `positions`$(B,16,3)$：$t=0$，$h$ 为行坐标，$w$ 为列坐标

$\to$ `MRoPEBlock` $\times 2$：QKV 投影 $\to$ $Q/K$ 按 $\mathrm{sections}=(16,24,24)$ 分别旋转 $\to$ 多头注意力 $\to$ FFN

$\to$ 对 16 个 token 求平均 $\to$ $(B,128)$ $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(128,10)$。

`MRoPE` 的 `_apply_rotary` 把 $Q/K$ 按 `torch.split(x, sections, dim=-1)` 拆成三段，每段用 `positions[..., idx]` 生成频率和 $\cos/\sin$，再做 `part*cos + rotate_half(part)*sin`，最后拼回。`MRoPEAttention` 一次投影生成 QKV，reshape 成 $(B,H,N,D)$，调用 `mrope(q,k,positions)` 后做缩放点积。`MRoPEBlock` 是 pre-norm 的注意力 + FFN 残差块。`MiniQwen2VL` 在 `__init__` 里构造 16 个 token 的三轴位置 buffer，`forward` 中扩展到 batch 维后逐层前向。

真实 Qwen2-VL 的结构可以概括为：视觉编码器处理动态分辨率图像，产生可变数量的视觉 token；连接器（如 MLP 合并相邻 token）压缩后送入 LLM；LLM 使用 M-RoPE 处理文本、图像和视频 token。视觉编码器侧也需要处理可变分辨率，例如去掉固定位置嵌入或使用二维位置编码；语言模型侧则用 M-RoPE 统一三种模态的位置语义。

## 5. 训练目标与推理流程

本课是 10 类分类，损失为交叉熵，优化器 AdamW、学习率 2e-3、weight_decay 1e-4、batch 64、15 epochs。`impl/results.md` 报告 291,210 个参数、最终 test_acc=0.3418、test_loss=1.9527，最高单轮 test accuracy 是 epoch 14 的 0.3809。它验证的是“16 个视觉 token 带 $(t=0,h,w)$ 三轴位置，M-RoPE 把 64 维 head 拆成 $16/24/24$ 三段旋转，注意力和反向传播正常”，不是动态分辨率的完整实现。

真实 Qwen2-VL 的训练目标是自回归下一个 token 的负对数似然，数据包括图像-文本、视频-文本、OCR、文档和 grounding 等；M-RoPE 的位置由预处理阶段根据图像/视频布局生成。推理时，图像先按 patch 大小对齐、编码、合并 token，再与文本拼接送入 LLM；视频先抽帧，每帧编码并赋予时间坐标，最后受最大 token 数限制。动态分辨率让同一模型能处理不同长宽比，但也要求推理框架支持变长视觉 token、动态 batching 和显存预算。

从 Qwen2-VL 到 Qwen2.5-VL，视觉编码器引入窗口注意力以降低高分辨率开销，视频侧引入动态 FPS 和绝对时间编码；到 Qwen3-VL，又出现 interleaved-MRoPE、DeepStack 和更长上下文。这些是后续课程 47、48 的主题。

## 6. 关键设计取舍与常见误区

**动态分辨率 vs 固定切图。** 固定切图把高分辨率图拆成多个 tile，每个 tile 缩放到固定大小，token 数可预测、batching 简单；但 tile 边界会割裂物体，长宽比也可能被改变。Naive Dynamic Resolution 保留原始比例、一次编码，细节更自然；代价是 token 数可变、显存和延迟不稳定，需要最大分辨率/最大 token 限制。

**M-RoPE 不是绝对位置编码。** 它旋转 $Q/K$，使注意力依赖相对位置；不是把 $(t,h,w)$ 向量加到 token 上。图像的时间坐标为 0，不代表“没有时间”，而是图像没有帧间变化；视频的时间坐标随帧递增，才让模型区分先后。文本的三轴坐标取同一位置索引，是为了让文本位置在三个维度上一致。

**RoPE 只旋转 $Q/K$。** $V$ 不旋转；如果误把 $V$ 也旋转，注意力聚合会改变语义。M-RoPE 的每个 section 内部仍是标准 RoPE，只是坐标来源不同。本课 $\mathrm{sections}$ 之和等于 $\mathrm{head\_dim}$；官方实现的分段细节以论文和代码为准，但“把 head 维度分给 $t/h/w$ 三个坐标”的思想一致。

**动态 token 数的代价。** 视觉 token 越多，OCR 和小目标可能更好，但注意力 $\mathcal{O}(N^2)$、KV cache 和延迟都上升；视频还要乘以帧数。实际系统通常设置最大像素数、最大帧数和总 token 预算，并在分辨率与抽帧之间做取舍。

**常见误区。** “动态分辨率就是任意输入尺寸”不成立，仍要对齐 patch、限制最大尺寸；“M-RoPE 只用于图像”错误，它同时服务文本、图像和视频；“token 越多一定越好”忽略了成本和上下文；“Naive Dynamic Resolution 没有代价”忽略了变长 batching 和显存；“M-RoPE 是三个独立的位置编码相加”也不准确，它是在不同维度段上旋转 $Q/K$。

## 7. 与本课机制实验的对应

`impl/core.py` 的函数与机制对应：`MRoPE` 实现三轴旋转，`MRoPEAttention` 实现带 M-RoPE 的多头注意力，`MRoPEBlock` 是残差块，`MiniQwen2VL` 串起 patch、位置、两层 block、平均池化和分类。`impl/run.py` 的 `evaluate`、`main` 负责训练与测试。

`impl/results.md` 验证了：四个 $8\times8$ patch 得到 16 个视觉 token；每个 token 有 $(t=0,h,w)$ 三轴位置；M-RoPE 把 64 维 head 拆成 $16/24/24$ 三段旋转，前向/反向正常；最终准确率 34.18%，最高单轮 38.09%。结果还记录了一个调试问题：自定义方法名 `_apply` 覆盖了 `nn.Module._apply`，导致 `model.to(device)` 失败，重命名为 `_apply_rotary` 后解决。这说明实现自定义模块时要避开 PyTorch 的内部方法名。

课程 README 的机制实验要求在 5090 上用 vLLM 部署 Qwen2-VL-7B-Instruct（优先 AWQ），测试不同分辨率图片、OCR 和视频抽帧，记录视觉 token 数、显存和 p95 延迟。当前 `impl` 没有加载官方权重，也没有动态分辨率和视频输入，因此这部分需要额外完成；本课代码只验证 M-RoPE 数据流。可做的消融：把 M-RoPE 换成普通一维 RoPE、把图像时间坐标从 0 改为帧序号、改变 $\mathrm{sections}$、改变 patch 大小、比较固定分辨率与动态 token 的准确率和成本。

## 8. 自测与论文阅读提示

合上材料回答：1）dynamic resolution 怎样把不同长宽比的图像变成动态视觉 token？2）M-RoPE 如何编码文本/图像/视频的位置？3）Naive Dynamic Resolution 相比固定切图有什么优势与代价？4）视频输入如何抽帧、编码和限制 token 数？5）动态 token 数对显存和吞吐有什么影响？6）为什么 M-RoPE 只旋转 $Q/K$，图像的时间坐标为什么取 0？

阅读 Qwen2-VL 原文（arXiv:2409.12191）时，先看 Naive Dynamic Resolution 和 M-RoPE 两节，再看视觉编码器/连接器如何处理可变分辨率，最后看视频、OCR 和评测设置。注意论文的模型规模和分数与本课 $32\times32$、16 个 token 的 toy 实验不是同一量级。读完后对照 Qwen2.5-VL（arXiv:2502.13923）的窗口注意力、动态 FPS 和绝对时间编码，说明“任意分辨率”路线下一步要解决什么问题。官方代码与权重见 QwenLM/Qwen2-VL；本课的 34.18% 只用于验证 M-RoPE 机制。

## 原始论文

- **标题**：Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution
- **作者**：Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai 等（Qwen Team）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2409.12191](https://arxiv.org/abs/2409.12191)
- **PDF**：[arxiv.org/pdf/2409.12191](https://arxiv.org/pdf/2409.12191)

## 官方资源

- [官方代码（QwenLM/Qwen2-VL）](https://github.com/QwenLM/Qwen2-VL)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)
- [官方权重（Qwen2-VL-7B-Instruct）](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)

## 学习仓库与补充资料

- [Qwen2-VL 官方示例与训练脚本](https://github.com/QwenLM/Qwen2-VL)
- [LLaMA-Factory 的 Qwen2-VL 微调支持](https://github.com/hiyouga/LLaMA-Factory)

## 读完要能回答

1. dynamic resolution 是怎样把不同长宽比的图像变成动态视觉 token 的？
2. M-RoPE 如何编码文本/图像/视频的位置？
3. Naive Dynamic Resolution 相比固定切图有什么优势与代价？
4. 视频输入如何抽帧、编码和限制 token 数？
5. 动态 token 数对显存和吞吐有什么影响？

## 机制实验（本地可跑）

在 5090 上用 vLLM 部署 Qwen2-VL-7B-Instruct（优先 AWQ），测试不同分辨率图片、OCR 和视频抽帧；记录视觉 token 数、显存和 p95 延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：45 · Qwen-VL](../45-qwen-vl/README.md) · [下一站：47 · Qwen2.5-VL →](../47-qwen2.5-vl/README.md)
