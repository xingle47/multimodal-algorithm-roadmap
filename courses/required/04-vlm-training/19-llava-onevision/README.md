# 19 · LLaVA-OneVision

> M2 · VLM 架构与训练　｜　必修　｜　主论文：**LLaVA-OneVision: Easy Visual Task Transfer**

> **提示**：LLaVA-OneVision 的训练管线在 LLaVA-NeXT 仓库中已标记为 legacy；新训练管线可继续关注 LMMs-Engine。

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

LLaVA-OneVision 用一个模型统一单图、多图和视频任务，重点看 AnyRes 输入、视觉 token 组织和跨任务迁移。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

图片的长宽比千差万别：发票、网页截图、表格、文档、海报都是窄长或扁平的，而多数视觉编码器要求固定方形输入。如果一律把图缩到 224×224 或 336×336，小字和细节就会糊掉；如果简单提高分辨率，又会让视觉 token 数暴增、语言模型上下文爆炸。LLaVA-OneVision 的 AnyRes 思路是：按长宽比把高分辨率图切成若干网格子图，每个子图分别编码，同时保留一张全局缩略图提供整体上下文，最后把子图和缩略图的视觉 token 拼成一条序列。这样既保留局部细节，又控制 token 预算。本课用 32×32 的 CIFAR 图实现 AnyRes 的切分、缩略图拼接和 token 形状检查：实现 `AnyResTiler`、共享的 `PatchEmbed`、`MiniLLaVAOneVision`，观察不同网格下的 crop 数与视觉 token 数。学完要能回答：AnyRes 如何为不同长宽比选择网格；子图 token 与全局缩略图 token 如何拼接；同一个模型如何服务单图、多图和视频；视觉 token 预算在任务之间如何分配；OneVision 的迁移实验说明了什么。

## 2. 前置知识

需要理解 ViT 的 patch 化、卷积、token/embedding、自注意力与 Transformer、位置编码、`[CLS]` 读出和分类头。还要能看懂 `torch.chunk` 沿某个维度切分张量、`F.interpolate` 做双线性缩放、`reshape` 与 `view` 的维度变化。最好知道 LLaVA 系列的基本结构：视觉编码器 → projector → 语言模型，图像 token 与文本 token 拼成一条序列。17、18 课讨论过“视觉 token 数影响序列长度和计算”，本课把它推进到“不同长宽比如何分配视觉 token”。视频/多图在本课不实际训练，但理解“一张图是一段可变长 token 序列”后，多图就是把多段这样的序列依次拼接，视频则是按帧或采样片段重复这个过程。

## 3. 核心概念与公式

记图像 $I\in\mathbb{R}^{3\times H\times W}$，宽高比 $a=W/H$。候选网格集合为 $\{(r,c)\}$，其中 $r$ 是行数、$c$ 是列数。选择规则是：先让网格宽高比 $c/r$ 尽量接近 $a$，比例相同时优先选择 tile 更多的网格。可写成

$$
\text{grid}^* = \operatorname*{argmin}_{(r,c)}\left(|c/r-a|,\; -(r\cdot c)\right)
$$

选定网格后，图像沿高度切成 $r$ 份、沿宽度切成 $c$ 份，得到 $T=r\cdot c$ 个子图，第 $(i,j)$ 个子图形状为 $(3,H/r,W/c)$。另外把整张图用双线性插值缩放到子图大小，作为 1 张全局缩略图。于是 crop 数 $M=T+1$，堆叠后形状为 $(B,M,3,h,w)$，其中 $h=H/r$、$w=W/c$。所有 crop 共享同一个 patch 编码器；若 patch 大小为 $p$，则每个 crop 产生 $(h/p)\cdot(w/p)$ 个视觉 token，总视觉 token 数为

$$
N_{\text{vis}} = M\cdot\frac{h}{p}\cdot\frac{w}{p} = (T+1)\cdot\frac{H}{r}\cdot\frac{W}{c}\cdot\frac{1}{p^2}
$$

这个式子揭示了本课一个反直觉现象：在 32×32 的小图实验中，网格从 $(1,1)$ 变成 $(2,2)$ 时，每个 crop 变小，单 crop token 从 $8\times8=64$ 降到 $4\times4=16$，所以总 token 反而从 128 降到 80。真实的 LLaVA-OneVision 会把每个 tile 编码到固定的高分辨率尺度，这时 tile 越多，总 token 通常越多；本课为了在 32×32 上做小实验，缩略图也被缩放到当前 tile 大小，因此 token 数随网格增多而下降。理解公式后就能分清“网格数”与“token 预算”不是简单的单调关系，取决于编码器的输入分辨率和共享权重。

## 4. 模型结构 / 算法流程与数据流

`AnyResTiler.choose_grid(H,W)` 计算 $\text{aspect}=W/H$，用 `min` 在候选中按 `(|c/r - aspect|, -(r*c))` 选择；$(2,2)$ 与 $(1,1)$ 在方形图上的比例为 1，但 $(2,2)$ 的 tile 更多，所以方形 32×32 自动选中 $(2,2)$。`forward` 用 `torch.chunk` 先沿行、再沿列切分，把子图 `stack` 成 $(B,T,3,h,w)$，再用 `F.interpolate` 生成整图缩略图并拼在子图后面，得到 $(B,T+1,3,h,w)$。`PatchEmbed` 是共享的 `Conv2d(3,64,kernel_size=4,stride=4)`，输入被 reshape 成 $(B\cdot M,3,h,w)$ 后编码，输出 $(B\cdot M,N,64)$，再 view 回 $(B,M\cdot N,64)$ 并把 tile 与 thumbnail 的顺序展平成一条视觉序列。`MiniLLaVAOneVision` 过 `projector`（Linear(64,64)），加一个可学习 [CLS]，加位置编码（预分配 $1+(\text{max\_tiles}+1)\cdot64$ 个位置，覆盖最大候选网格），再经过 2 层 pre-norm Transformer，最后取 [CLS] 经 LayerNorm 和 `Linear(64,10)` 做 CIFAR 十分类。run.py 打印各候选网格的 crop 数、视觉 token 数和实际 projector 输入 shape。

## 5. 训练目标与推理流程

本课是分类任务，目标是交叉熵。数据 2048 训练/512 测试，batch=64，8 个 epoch，AdamW，学习率 2e-3。推理时先自动选网格、切 tile 与缩略图，再编码、投影、拼接、送入 Transformer，取 [CLS] logits 做 argmax。results.md 显示：网格 $(1,1)$ 有 2 个 crop（1 个 tile + 1 个缩略图）、128 个视觉 token；$(1,2)$ 与 $(2,1)$ 各有 3 个 crop、96 个 token；$(2,2)$ 有 5 个 crop、80 个 token；自动选择为 $(2,2)$，projector 输入 shape 为 $(2,80,64)$，最终 test_acc=0.3496，参数量 95,626。这里可以看到 AnyRes 的完整链路：先决定网格，再切分，再加全局缩略图，再共享编码、投影和拼接。推理阶段只需要前向，不需要生成文本；真实 OneVision 则以自回归方式生成回答，视觉 token 作为 prompt 的一部分。统一单图、多图、视频的关键在于：模型不依赖固定数量的图像输入，而是接受可变的视觉 token 序列；多图和视频只是把多段视觉 token 与文本 token 交替拼接，并用训练时见过的 token 预算控制长度。

## 6. 关键设计取舍与常见误区

第一，网格选择要兼顾长宽比与 token 预算：比例更接近能减少切分畸变，tile 更多能保留细节，但代价是更多 token 和算力。第二，子图与缩略图缺一不可：子图看细节，缩略图看全局；只有子图会让模型失去整体结构，只有缩略图会丢失小字和局部细节。第三，所有 crop 共享同一个视觉编码器，既省参数又能保持尺度一致；共享也意味着编码器要在不同尺度上表现稳定，真实系统通常固定 tile 的输入分辨率。第四，位置编码长度要留出余量，否则候选网格变大时 token 会被截断；本课以最大 tile 数预分配位置，是工程上常见做法。第五，视觉 token 预算要在任务间分配：文档/OCR 需要更多 token，自然图像问答可能少一些；多图和视频更要限制每张图或每帧的 token 数。第六，本课的 token 数随网格增多而减少，是因为小图与缩略图被缩放到 tile 大小；不要把这个 toy 现象当成真实 OneVision 的结论，真实模型通常 tile 越多 token 越多。第七，高分辨率与 OCR/文档理解强相关，但不能只看分辨率，还要看视觉编码器训练时的分辨率和语言模型的上下文长度。

## 7. 与本课机制实验的对应

`impl/core.py` 中，`AnyResTiler` 负责网格选择与切分，`PatchEmbed` 负责共享 patch 编码，`MiniLLaVAOneVision` 负责投影、拼接、位置编码与分类；`token_count` 返回 crop 数与视觉 token 数。`impl/run.py` 先枚举候选网格打印 token 数，再自动选网格并打印 projector 输入 shape，最后训练 8 个 epoch 报告 test_acc；`impl/results.md` 给出 128、96、96、80 的 token 数、$\text{auto\_grid}=(2,2)$、$\text{projector\_input}=(2,80,64)$ 和 test_acc=0.3496。这与 README 的机制实验目标完全对应：观察多尺度/网格切分与全局缩略图拼接，检查 token 数变化和 projector 输入 shape。一个值得保存的“反直觉样例”就是网格从 $(1,1)$ 到 $(2,2)$ 时 token 数下降，解释见第 3 节公式；另一个观察是最终准确率 34.96%，只比 17、18 课的 31–34% 略高，说明这种简化模型并没有从根本上解决视觉理解，只是验证了数据流。扩展时可把候选网格加入 $(1,3)$、$(3,1)$ 等，观察长宽比更大的图像如何分配 token。

## 8. 自测与论文阅读提示

合上讲义回答 README 的五个问题，并手算：给定一张 100×300 的图，候选网格为 $(1,1)$、$(1,2)$、$(2,1)$、$(2,2)$，哪个网格比例最接近、token 数如何计算。然后读 LLaVA-OneVision: Easy Visual Task Transfer（arXiv:2408.03326），重点看 AnyRes 的网格选择、视觉 token 如何组织、单图/多图/视频的统一方式以及跨任务迁移实验；注意区分论文里的真实配置与本课的小实验。也可对照官方仓库 LLaVA-VL/LLaVA-NeXT 中的视觉预处理代码。建议自测时能解释：为什么需要缩略图；为什么共享 patch 编码器；多图与视频如何复用同一套 token 序列接口；如果把 patch 大小改为 8，token 数如何变化；为什么本课的 token 数随 tile 数增加而减少而真实模型通常相反。最后思考 token 预算的工程问题：在固定上下文长度下，如何为单图、多图、视频分配视觉 token，并在文档理解与自然图像问答之间权衡。

## 原始论文

- **标题**：LLaVA-OneVision: Easy Visual Task Transfer
- **作者**：Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Yanwei Li, Ziwei Liu, Chunyuan Li
- **发表**：arXiv 2024 / 技术报告（2024）
- **arXiv**：[abs/2408.03326](https://arxiv.org/abs/2408.03326)
- **PDF**：[arxiv.org/pdf/2408.03326](https://arxiv.org/pdf/2408.03326)

## 官方资源

- [官方代码（LLaVA-VL/LLaVA-NeXT）](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [官方项目页](https://llava-onevision.lmms-lab.com/)
- [官方权重（0.5B）](https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov)
- [官方权重（7B）](https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov)

## 学习仓库与补充资料

- [LLaVA-NeXT 官方仓库](https://github.com/LLaVA-VL/LLaVA-NeXT)
- [0.5B 模型卡](https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov)

## 读完要能回答

1. AnyRes 如何把不同长宽比的图像切成多个子图？
2. 子图 token 与全局缩略图 token 如何拼接？
3. 同一个模型如何服务单图、多图和视频？
4. 视觉 token 预算在任务之间如何分配？
5. OneVision 的迁移实验说明了什么？

## 机制实验（本地可跑）

实现 AnyRes：对 CIFAR-10 图像做多尺度/网格切分与全局缩略图拼接，检查 token 数变化和 projector 输入 shape。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：18 · What Matters When Building VLMs](../18-what-matters-vlm/README.md) · [下一站：20 · 多模态数据工程：过滤、去重、配比与许可 →](../../05-data-eval-align/20-multimodal-data/README.md)
