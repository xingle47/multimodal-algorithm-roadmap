# 50 · InternVL 1.5

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites**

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

这篇报告系统展示了开源模型如何缩小与 GPT-4V 的差距，动态高分辨率输入是其中最值得关注的工程点。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

InternVL 1.5 是一份技术报告，重点回答：开源多模态模型如何缩小与商业闭源模型的差距；在视觉侧最关键的是“动态高分辨率输入”。高分辨率图像若整体送进 ViT，patch 数按面积增长，送入 LLM 的视觉 token 也随之膨胀，显存与延迟难以接受。本课实现两个机制：把图像按宽高比切成动态 tile，并追加一张整图缩略图；再用 pixel unshuffle 类重排把视觉 token 折叠压缩。

读完要能回答：动态高分辨率如何把大图切成 tile；pixel shuffle/visual token 压缩如何影响质量与速度；为什么高质量 OCR 数据重要；InternVL 1.5 与 GPT-4V 的差距体现在哪些评测；多图/视频输入如何组织。实验用 $32\times32$ CIFAR 小图，把“细节 tile + 全局缩略图 + 压缩 token”的接口跑通。

## 2. 前置知识

需要卷积与 stride、特征图尺寸计算；torch.chunk/cat/interpolate；张量形状 $(B,C,H,W)$ 与 $(B,N,D)$ 的转换；注意力中 token 数与计算量的关系；PixelShuffle 与 PixelUnshuffle 的定义；按宽高比切图；训练/测试与过拟合。特别地，$\mathrm{PixelUnshuffle}(r)$ 把 $(C,H,W)$ 中 $r\times r$ 邻域的空间信息搬到通道，得到 $(C\cdot r^2,H/r,W/r)$：空间 token 减少、通道增加、信息总量不变；PixelShuffle 方向相反。可以把“token 数”理解为 LLM 要读的图片片段数量：tile 越多，细节越多，但 token 越多、上下文和计算成本越高。

## 3. 核心概念与公式

动态切块的网格由图像宽高比决定。设原图高 $H$、宽 $W$，代码中 $\mathrm{aspect}=W/H$：$\mathrm{aspect}>1.5$ 取 $1\times2$，$\mathrm{aspect}<1/1.5$ 取 $2\times1$，否则 $2\times2$。若选择 $R$ 行 $C$ 列，则每块高 $h=H/R$、宽 $w=W/C$；总块数 $R\cdot C$，再额外加 1 张缩略图。缩略图把整图双线性插值到 $(h,w)$，因此每张输入图得到 $R\cdot C+1$ 个相同尺寸的 crop。本课输入 $32\times32$、$\mathrm{aspect}=1$，选 $2\times2$，得到 4 张 $16\times16$ tile 和 1 张 $16\times16$ 缩略图，打包形状 $(5B,3,16,16)$。

为什么缩略图不能省？tile 只含局部，模型需要通过缩略图获得整图上下文，否则“图里有没有某物”“整体布局是什么”等信息可能被切断。为什么压缩 token？假设每个 tile 经编码还有 $M$ 个空间 token，总 token 数约为 $(R\cdot C+1)\cdot M$。用 $\mathrm{PixelUnshuffle}(2)$ 把 $2\times2$ 邻域折叠进通道，空间 token 变为 $M/4$，代价是通道变为 4 倍；在进入 LLM 前，token 数的减少直接缩短上下文，并降低 self-attention 的序列成本。

输出 token 数可写成 $T=(R\cdot C+1)\cdot(h/p)\cdot(w/p)/r^2$，其中 $p$ 是 patch 或等效下采样步长，$r$ 是 unshuffle 倍数（本课 $r=2$）。注意力复杂度随 $T$ 二次增长，而视觉编码器卷积的计算随像素面积增长，因此“切多少块、压缩多少”是质量与成本的旋钮。

## 4. 模型结构 / 算法流程与数据流

`core.py` 的三个模块：

- DynamicTiler：$\mathrm{choose\_grid}(H,W)$ 返回 $(\mathrm{rows},\mathrm{cols})$；forward 用 torch.chunk 先按高再按宽切块，cat 成 $(B\cdot R\cdot C,3,h,w)$；F.interpolate 生成缩略图；与 tiles 拼接得到 $(B\cdot(R\cdot C+1),3,h,w)$，并返回每图 tile 数。
- TileEncoder：共享的两层 $\mathrm{stride}=2$ 卷积 ($3\to32$、$32\to32$)，输入 $16\times16$ 得到 $(N,32,4,4)$；$\mathrm{PixelUnshuffle}(2)$ 得 $(N,128,2,2)$，空间 token 从 16 降到 4；对空间平均得 $(N,128)$；$\mathrm{Linear}(128,\mathrm{d\_model})$ 输出 $(N,\mathrm{d\_model})$。
- MiniInternVL15：tiler $\to$ tile_encoder $\to$ $\mathrm{view}(\mathrm{num\_tiles}+1,B,-1)$ $\to$ 对 crop 求平均 $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(\mathrm{d\_model},10)$。输入 $(B,3,32,32)$，输出 $(B,10)$。

数据流中的关键对齐是 view：打包顺序是“tile1..tilek、thumbnail”交错于 batch 维，通过 $(\mathrm{num\_tiles}+1,B,-1)$ 再 mean(dim=0) 恢复“每图特征”。真实 InternVL 1.5 用 InternViT、$448\times448$ tile、最多 12 个 tile 以及缩略图，并把压缩后的视觉 token 与 LLM 训练对齐；本课只保留结构接口。

## 5. 训练目标与推理流程

本课仍是分类，用交叉熵。`run.py` 在 2048 张训练图、512 张测试图上训练 15 个 epoch：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，图像先按训练集均值/标准差标准化；每轮打印 train_loss、test_loss、test_acc，模型共 19,306 参数。结果：最终 test_acc=0.3672、test_loss=1.8763；最高单轮准确率是 epoch 10 的 0.4531；训练 loss 最终降到 1.0992，说明出现过拟合。

真实流程则是：图像按动态网格切成 tile 并加缩略图，经过视觉编码器和 token 压缩，把视觉 token 拼进 LLM 的序列，再通过多阶段训练（对齐、指令微调等）学习 OCR、图表、VQA 等任务；推理时更换 tile 数量就会改变 token 预算，从而影响速度、显存和细节保留。高质量 OCR/文档数据的作用在于教模型把视觉局部字符映射到文本，而不只是靠架构；没有相应数据，切得再细也难获得稳定的文字识别能力。

## 6. 关键设计取舍与常见误区

第一，分辨率不是越高越好，也不是越低越好。tile 多保留细节，便于小字和表格；但 token 数、显存、延迟都会上升，而且模型需要见过类似尺度。用缩略图补全局、用压缩降 token，是把“细节”和“上下文/成本”同时纳入设计。

第二，PixelUnshuffle 不是 PixelShuffle。本课要把 token 数减少 4 倍，所以用 $\mathrm{PixelUnshuffle}(2)$，通道 $32\to128$；若误用 $\mathrm{PixelShuffle}(2)$，通道 $32\to8$、空间变大，后续线性层会因形状不匹配报错。论文中“pixel shuffle token compression”是泛称，实际方向要看目的：压缩 token 对应 unshuffle 类操作。

第三，压缩并非无损。把 $2\times2$ 空间折叠到通道保留了局部信息，但再对空间做平均就丢失了位置信息；本课用平均池化是为了分类接口，真实 VLM 通常保留压缩后的 token 序列给 LLM，并配合位置编码，不能把本课的平均池化当成完整方案。

第四，OCR 质量有限并不等于模型无效。本课只用 $32\times32$ CIFAR，分辨率、数据和任务都无法体现 OCR 优势；论文中的差距应看具体评测设置、数据与模型规模，不能拿本课的 36.72% 去对比论文指标。

## 7. 与本课机制实验的对应

函数对应：DynamicTiler.choose_grid 按宽高比决定网格，DynamicTiler.forward 产出 tiles 和 thumbnail 并返回每图 crop 数；TileEncoder 用共享卷积 + PixelUnshuffle 验证 token 压缩；MiniInternVL15.forward 把 crop 特征重新分组求平均后分类。`run.py` 的 evaluate 计算平均交叉熵与准确率，main 固定随机种子、构建模型、训练并报告。

结果（本地 results.md）：params=19,306；tile_grid=2x2、thumbnail=1；最终 test_acc=0.3672，test_loss=1.8763；最高单轮 0.4531。可做的消融：去掉缩略图、把 $2\times2$ 改成 $1\times2/2\times1$（用非方形输入）、改用 PixelShuffle 或去掉 unshuffle 比较 token 数与精度，观察“细节—token—过拟合”的权衡。

## 8. 自测与论文阅读提示

自测：1）动态 tile 如何随宽高比改变块数与尺寸？2）缩略图为什么不可省？3）$\mathrm{PixelUnshuffle}(2)$ 把 $(N,32,4,4)$ 变成什么形状？4）token 压缩如何减少 LLM 上下文？5）tile 越多，OCR 质量与速度如何权衡？6）本课 $2\times2$ 与真实动态分辨率的差别是什么？

阅读报告时先看动态高分辨率的设计动机和流程图，再看数据配比（尤其 OCR/图表数据）与评测；接着看 token 压缩和多图/视频的组织方式，最后看报告的局限。与 GPT-4V 的比较应关注评测类型和设置，定性理解“差距在缩小”即可，不要套用未核实的数字。报告页面：https://arxiv.org/abs/2404.16821

## 原始论文

- **标题**：How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites
- **作者**：Zhe Chen, Weiyun Wang 等（InternVL Team）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2404.16821](https://arxiv.org/abs/2404.16821)
- **PDF**：[arxiv.org/pdf/2404.16821](https://arxiv.org/pdf/2404.16821)

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL-Chat-V1-5）](https://huggingface.co/OpenGVLab/InternVL-Chat-V1-5)

## 学习仓库与补充资料

- [InternVL 官方示例与推理脚本](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. 动态高分辨率输入如何把大图切成 tile？
2. 像素重排 / visual token 压缩如何影响质量与速度？
3. 为什么高质量 OCR 数据对 VLM 如此关键？
4. InternVL 1.5 与 GPT-4V 的差距体现在哪些评测？
5. 多图/视频输入如何组织？

## 机制实验（本地可跑）

用 vLLM 或 transformers 部署 InternVL-Chat-V1-5，测试不同分辨率/tile 配置对 OCR 和图表问答的影响；记录视觉 token 数和显存。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：49 · InternVL](../49-internvl/README.md) · [下一站：51 · InternVL 2.5 →](../51-internvl-2.5/README.md)
