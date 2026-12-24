# 63 · Cambrian-1

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs**

> **提示**：Cambrian-1 的 3B 权重约 15GB、8B 约 31GB；本课程优先跑通 SVA 结构和轻量实验，权重按需再吃。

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

Cambrian-1 从“视觉中心”出发，系统比较 20 多种视觉编码器、连接器和训练数据，并开源模型、代码、数据和评测套件，是一篇方法 + 资源都很完整的论文。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Cambrian-1 从“视觉中心”出发，系统比较 20 多种视觉编码器、连接器和训练数据，并开源模型、代码、数据和评测套件。课程问题包括：为什么说视觉表征是当前 MLLM 的瓶颈；Spatial Vision Aggregator（SVA）如何融合多个视觉 backbone；不同视觉编码器的监督信号和分辨率如何影响 VLM；如何用 CV-Bench 这类视觉中心 benchmark 做评测；开放的代码与数据策略为什么重要。机制实验实现简化 SVA：两条视觉流加可学习 query 与空间位置编码，验证跨尺度融合和输出 token 数。

## 2. 前置知识

需要 patch 化、卷积 backbone、多头注意力与交叉注意力、位置编码（正弦/余弦或可学习）、多尺度特征图。理解“视觉 token 数”与注意力的关系，以及不同 backbone 的预训练目标（对比学习、自监督重建、有监督分类）会给出互补表征。

## 3. 核心概念与公式

设两条视觉流：细粒度 $\mathrm{patch}=4$ 得 64 个 token，粗粒度 $\mathrm{patch}=8$ 得 16 个 token。直接拼接会出现“尺度不同、网格不同”的问题，因此每个 token 先加自己的 2D 位置编码 $\varphi(h,w)$ 与层级 embedding $e_l$：$X=[F_{\mathrm{fine}}+\varphi_{\mathrm{fine}}+e_0;\ F_{\mathrm{coarse}}+\varphi_{\mathrm{coarse}}+e_1]\in\mathbb{R}^{80\times d}$。$e_l$ 让模型知道 token 来自哪一种尺度，$\varphi$ 让不同网格的行列位置可区分；缺了它们，拼接后的 token 会丢失空间身份。

SVA 用 8 个可学习 query $Z\in\mathbb{R}^{8\times d}$ 从 80 个 token 中抽取信息：query 带 2D 位置（本课 $4\times2$ 网格），先归一化，再做交叉注意力 $A=\mathrm{softmax}(QK^\top/\sqrt{d})V$，其中 $Q=\mathrm{LN}(Z+\varphi_q)$、$K=\mathrm{LN}(X)$、$V=\mathrm{LN}(X)$，输出 $Q+A$；再接 FFN 残差，得到 8 个视觉摘要。本课实现的是标准多头注意力；官方 SVA 使用 deformable attention，会为每个 query 在图像平面采样若干参考点并学习偏移，以更少计算关注局部位置。query 数固定，因此无论输入多少尺度、多少 token，最终给 LLM 的视觉 token 都是固定 8 个。CV-Bench 一类视觉中心评测通过二/三维空间关系、深度和计数等任务，减少语言先验，检验视觉表征本身。

## 4. 模型结构 / 算法流程与数据流

本课数据流：图像 $(B,3,32,32)$ 同时进入 `fine`（$\mathrm{patch}=4$）与 `coarse`（$\mathrm{patch}=8$）两个 `PatchEncoder`，分别得 64 与 16 个 $(B,64)$ token；分别加 `fine_pos`/`coarse_pos` 与 `level_embed[0/1]`；拼接成 $(B,80,64)$；`SpatialVisionAggregator` 用 query 位置与 8 个可学习 query 做交叉注意力，输出 $(B,8,64)$；对 8 个 query 取均值，LayerNorm 后 Linear(64→10)。参数量 50,506。官方 Cambrian-1 则连接多个强视觉编码器（不同分辨率与预训练信号），把多路特征按 SVA 方式融合后送入 LLM，并用大规模开放多模态数据训练。

## 5. 训练目标与推理流程

本地实验是 CIFAR-10 分类，交叉熵损失，AdamW、lr=2e-3、weight_decay=1e-4、batch=64、8 epochs；`results.md` 给出最终 test_acc=0.3887、test_loss=1.7086，耗时 13.29s。真实系统通常先训练连接器或 SVA 做视觉-语言对齐，再做多任务指令微调；推理时图像经多编码器得到多尺度 token，SVA 压缩到固定数量后与文本一起送入 LLM。

## 6. 关键设计取舍与常见误区

第一，增加视觉编码器和分辨率能带来互补信息，但视觉 token 与计算、显存都会增加；SVA 把 80 个 token 压到 8 个，利于 LLM 端成本，却可能丢细节，对 OCR、检测等精细任务未必合适。第二，多尺度 token 直接 concat 而不加位置与层级编码，token 无法区分尺度，是常见实现错误。第三，query 数、query 位置网格和层级 embedding 都是可调设计；query 太少会瓶颈，太多则失去压缩意义。第四，官方 SVA 的 deformable attention 与普通交叉注意力在计算和空间选择性上不同，不能把二者完全等同。第五，开放数据/代码降低了复现门槛，但许可、清洗、评测对齐的成本高；CV-Bench 也不能替代端到端真实任务评测。第六，视觉编码器的预训练目标与分辨率会改变下游结果，“换更大模型”不是唯一结论，需要按任务做对照。

## 7. 与本课机制实验的对应

`core.py` 中 `PatchEncoder` 产生指定 patch 大小的 token；`sincos_2d` 生成 2D 位置；`SpatialVisionAggregator` 实现 query 位置、归一化与交叉注意力；`MiniCambrian` 组装两条流、层级 embedding 与分类头。`run.py` 先打印 fine/coarse/fused/query 形状（64、16、80、8），再训练并输出 test_acc。可做的消融：只保留一条流、去掉位置或层级 embedding、把 query 数改为 4/16、用 mean pooling 替代 query 注意力；失败样例可记录丢掉位置编码后精度下降，或训练不稳定。

## 8. 自测与论文阅读提示

回答 README 的六问：为何视觉表征是 MLLM 瓶颈；SVA 如何融合多个 backbone；监督信号与分辨率如何影响 VLM；CV-Bench 如何评测；开放数据/代码为何重要；多尺度融合的代价。读 arXiv:2406.16860 时，先看视觉编码器对比的动机与实验设计，再读 SVA 的结构与 deformable attention 细节，接着看数据、指令微调和 CV-Bench，最后看“视觉中心”结论的边界。结合本地 `code/cambrian` 的 `multimodal_encoder` 与 `multimodal_projector` 目录，核对不同 encoder 的输出如何被投影和拼接；再思考迁移点：项目是否真的需要多 backbone，还是先把分辨率与数据质量做对更划算。

## 原始论文

- **标题**：Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs
- **作者**：Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Austin Wang, Rob Fergus, Yann LeCun, Saining Xie
- **发表**：NeurIPS 2024（2024）
- **arXiv**：[abs/2406.16860](https://arxiv.org/abs/2406.16860)
- **PDF**：[arxiv.org/pdf/2406.16860](https://arxiv.org/pdf/2406.16860)

## 官方资源

- [官方代码（cambrian-mllm/cambrian）](https://github.com/cambrian-mllm/cambrian)
- [官方权重（Cambrian-phi3-3b）](https://huggingface.co/nyu-visionx/cambrian-phi3-3b)
- [官方权重（Cambrian-8b）](https://huggingface.co/nyu-visionx/cambrian-8b)

## 学习仓库与补充资料

- [Cambrian-1 官方仓库](https://github.com/cambrian-mllm/cambrian)
- [Cambrian-1 模型集合](https://huggingface.co/collections/nyu-visionx/cambrian-1-models)

## 读完要能回答

1. 为什么说视觉表征是当前 MLLM 的瓶颈？
2. Spatial Vision Aggregator（SVA）如何融合多个视觉 backbone？
3. 不同视觉编码器的监督信号和分辨率如何影响 VLM？
4. 如何用 CV-Bench 这类视觉中心 benchmark 做评测？
5. Cambrian-1 的开放数据/代码策略为什么重要？

## 机制实验（本地可跑）

实现一个简化 Spatial Vision Aggregator：两条视觉特征流 + 可学习 query + 空间位置编码，用 CIFAR-10 小 batch 验证跨尺度融合和输出 token 数。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：62 · InstructBLIP](../62-instructblip/README.md) · [下一站：64 · Molmo & PixMo →](../64-molmo/README.md)
