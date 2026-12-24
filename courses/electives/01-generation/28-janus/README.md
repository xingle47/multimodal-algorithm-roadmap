# 28 · Janus

> G · 生成模型（选修）　｜　选修　｜　主论文：**Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation**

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

Janus 指出“理解”和“生成”对视觉表征的要求不同，因此解耦两条视觉编码路径，再交给共享 Transformer 处理。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Janus 处理“统一多模态理解与生成”的一个核心矛盾：理解任务需要语义、类别和全局信息，生成任务需要保留颜色、纹理、位置等细粒度细节；如果两种任务共用一个视觉 encoder，视觉表征可能互相牵制。Janus 的答案是解耦视觉编码：理解路径使用语义型 encoder（官方如 SigLIP），生成路径使用能还原图像的 tokenizer（官方如 VQ tokenizer），两路 token 再进入同一个共享 Transformer 联合建模；文本仍走自己的 tokenizer 和文本 token。本课要回答：为什么理解和生成可能需要不同视觉 encoder；共享 Transformer 如何处理两条路径；解耦视觉编码与统一序列建模是否矛盾；生成解码器如何还原图像；Janus-Pro 在数据和规模上改进了什么。机制实验用分类分支和重建分支验证双路编码、共享主干以及两路梯度通路。

## 2. 前置知识

需要 ViT/patch embedding、SigLIP 类语义编码器的直觉、VQ-VAE/向量量化、embedding 和 Transformer、自回归序列生成、分类交叉熵、MSE 重建、类型/位置 embedding。还要知道连续视觉特征与离散视觉 token 的区别：连续特征保留更多细节，离散 token 便于用语言模型式的自回归建模，但会引入量化误差。理解“共享 Transformer 参数”与“共享视觉 tokenizer/词表”不是同一件事。

## 3. 核心概念与公式

Janus 让同一张图像产生两路表示。本课的简化定义为：

$$
\begin{aligned}
u&=E_u(x)\in\mathbb{R}^{B\times64\times D}\quad(\text{理解路径语义 token}),\\
g&=E_g(x)\in\mathbb{R}^{B\times64\times D}\quad(\text{生成路径 token}).
\end{aligned}
$$

两路拼接后加类型和位置信息：

$$
S=[u,g]+\mathrm{type\_embedding}+\mathrm{pos\_embedding}\in\mathbb{R}^{B\times128\times D}
$$

共享 Transformer 对 $S$ 做标准的自注意力与 FFN，输出 $S'$。理解分支取前 64 个 token，做均值池化后接分类头：

$$
z_{\mathrm{cls}}=\mathrm{Linear}\big(\mathrm{mean}(S'[:, :64],\ \mathrm{dim}=1)\big)\in\mathbb{R}^{B\times10}
$$

生成分支取后 64 个 token，经过转置卷积解码器还原：

$$
\hat{x}=D_{\mathrm{gen}}(S'[:, 64:])\in\mathbb{R}^{B\times3\times32\times32}
$$

本课训练损失为

$$
L=\mathrm{CE}(z_{\mathrm{cls}},y)+\mathrm{MSE}(\hat{x},x)
$$

`type_embedding` 给两路 token 不同的类型标记，避免模型只靠位置猜分支；位置 embedding 让序列中每个 token 有顺序。共享 Transformer 让理解 token 和生成 token 在同一序列里互相注意，但两路 encoder 权重不共享，因此可以保留不同的视觉归纳偏置。本课的 generation branch 是连续图像重建，不是 Janus 官方的离散 VQ token 自回归生成；这是结构验证上的简化，不能用 MSE 评价真实图像生成质量。

官方 Janus 的核心是“decoupled visual encoding”：理解 encoder 负责给多模态理解提供语义特征，生成 encoder 负责把图像编码为适合重建/生成的视觉 token（如 VQ token）；文本、视觉理解 token、视觉生成 token 在同一 Transformer 中交互，但各自的 tokenizer/embedding 独立。理解训练通常是文本 token 的预测，生成训练是视觉 token 的自回归预测，共享 Transformer 参数同时被两条路径更新。解耦与统一并不矛盾：统一的是序列建模的主干和跨模态交互，不要求所有模态共享同一个 tokenizer。

## 4. 模型结构 / 算法流程与数据流

本课数据流：图像 $(B,3,32,32)$ 同时送入 `UnderstandingEncoder` 和 `GenerationEncoder`。前者用 `Conv2d(3→64, kernel=4, stride=4)` 得到 $(B,64,64)$ 的语义 token；后者用两层 stride-2 卷积（$32\to16\to8$，每层 BatchNorm + GELU）得到 $(B,64,64)$ 的生成 token。两路拼接后加 type/position embedding，得到 $(B,128,64)$，送入两层 `nn.TransformerEncoderLayer`。理解分支前 64 token 均值池化后接 `Linear(D,10)`，生成分支后 64 token 送入 `GenerationDecoder`：`ConvTranspose2d` 两次，$8\times8\to16\times16\to32\times32$，输出 $(B,3,32,32)$。官方 Janus 中，理解路径的语义 encoder、生成路径的 VQ tokenizer 和共享 Transformer 是分开的模块，生成时先自回归产生视觉 token，再由 VQ decoder 变成像素；理解时使用理解 encoder 的视觉 token 与文本 token 一起生成文本。

## 5. 训练目标与推理流程

本课设置 8 个 epoch、batch=64、AdamW lr=2e-3，联合优化分类交叉熵和重建 MSE。推理时直接前向得到分类 logits 和重建图；结果 `test_acc=0.3984`、`test_mse=0.0757`（图像做了标准化）。官方推理分为两类：理解时把图像经 understanding encoder 编码，与文本 prompt 一起输入共享 Transformer，自回归生成文本；生成时把提示文本送入共享 Transformer，自回归生成离散视觉 token，再经 VQ decoder 还原为图像。生成推理需要按 token 顺序解码，理解和生成共享主干但不共享视觉 tokenizer。

关键验证是梯度通路：`run.py` 在第一步分别计算分类损失和重建损失对共享 Transformer 参数的梯度，得到 `shared_cls=0.101504`、`shared_recon=0.016581`；理解 encoder 参数梯度范数 0.443567、生成 encoder 参数梯度范数 0.341467。这说明两条分支的损失都传到了共享参数，两个 encoder 也都参与了训练；仅看前向形状不够，必须做这种梯度检查，否则“共享 Transformer”可能只是拼接后由一条分支主导。

## 6. 关键设计取舍与常见误区

第一，为什么要解耦：理解需要语义抽象，生成需要像素级重建细节，一个 encoder 的中间特征很难同时最优；解耦让两边各自使用更合适的 tokenizer，而共享 Transformer 负责跨模态交互和任务适配。第二，解耦 vs 统一：共享主干保证了参数效率和跨模态迁移，但视觉 token 空间不同，模型需要 type embedding、投影层或 adapter 来对齐；这增加了参数和训练复杂度。第三，本课的 `GenerationEncoder` 是卷积 encoder，解码器是 transposed conv；官方生成路径通常是 VQ tokenizer（编码成离散码）加自回归模型（生成码）再加 VQ decoder。后者能做“生成”，本课的 MSE 重建只能说明信息可恢复，不能说明能采样新图像。第四，`type_embedding` 是必要的：否则拼接序列里同样位置的两路 token 难以区分，模型可能只学位置偏置。第五，共享 Transformer 同时被两种损失训练，可能出现梯度冲突或任务失衡；本课用损失相加，未做权重和调度消融，不能声称最优。第六，Janus-Pro 在数据和模型规模上的改进来自 README 的概述；这些改进不代表本课 toy 结果，也不能把 39.84% 分类准确率与论文性能比较。第七，MSE 对标准化图像是连续回归指标；真实生成图像的质量还需要分布、感知和条件保真度等评价，不能互相替代。

## 7. 与本课机制实验的对应

`UnderstandingEncoder`、`GenerationEncoder`、`GenerationDecoder` 和 `MiniJanus` 对应双路编码、共享 Transformer 与两支输出。`impl/results.md` 给出：模型 133,357 参数；输出形状 `u_tokens=(2,64,64)`、`g_tokens=(2,64,64)`、`merged=(2,128,64)`、`cls=(2,10)`、`recon=(2,3,32,32)`；梯度检查 `shared_cls=0.101504`、`shared_recon=0.016581`、`understanding_enc=0.443567`、`generation_enc=0.341467`；8 个 epoch 后 `test_acc=0.3984`、`test_mse=0.0757`。这些数字验证了：理解路径和生成路径各有 64 个 token，拼接成 128 个；分类和重建 loss 都对共享 Transformer 产生梯度；两个 encoder 也都收到梯度，解耦结构和梯度通路成立。与官方实现的差异见 `impl/README.md`：官方用真实理解 encoder（如 SigLIP）和生成 tokenizer（如 VQ）及大规模多模态训练，本课用两个小卷积 encoder 和重建 decoder 代替真实 tokenizer，共享 Transformer 仅 2 层 64 维，没有文本理解、指令生成和真实图像生成；这里的“生成”是连续 MSE 重建。

## 8. 自测与论文阅读提示

合上讲义回答 README 的五个问题：为什么理解和生成可能需要不同的视觉 encoder；Janus 的共享 Transformer 如何处理两条视觉路径；解耦视觉编码与统一 token 空间是否矛盾；生成解码器如何把离散视觉 token 还原成图像；Janus-Pro 在数据和模型规模上改进了什么。阅读《Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation》（arXiv:2410.13848），重点看双视觉 encoder 的结构、共享 Transformer 的输入组织、理解/生成两套训练目标，以及 Janus-Pro 的数据与规模实验；再对照 Show-o（共享主干、不同建模方式）和 Chameleon（纯自回归统一 token）比较设计取舍。自测时请能写出两路 token 的拼接方式和 type embedding 的作用，解释为什么不能把本课的 MSE 重建当作真实生成能力，并设计一个消融：如果两路共享同一个 encoder，分类准确率或重建 MSE 会怎样变化，为什么。

## 原始论文

- **标题**：Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation
- **作者**：Chengyue Wu, Xiaokang Chen, Zhiyu Wu, Yiyang Ma, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie, Xingkai Yu, Chong Ruan, Ping Luo
- **发表**：CVPR 2025（2024）
- **arXiv**：[abs/2410.13848](https://arxiv.org/abs/2410.13848)
- **PDF**：[arxiv.org/pdf/2410.13848](https://arxiv.org/pdf/2410.13848)

## 官方资源

- [官方代码（deepseek-ai/Janus）](https://github.com/deepseek-ai/Janus)
- [官方权重（Janus-1.3B）](https://huggingface.co/deepseek-ai/Janus-1.3B)
- [官方权重（Janus-Pro-1B）](https://huggingface.co/deepseek-ai/Janus-Pro-1B)

## 学习仓库与补充资料

- [Janus 官方仓库](https://github.com/deepseek-ai/Janus)
- [Janus-1.3B 模型卡](https://huggingface.co/deepseek-ai/Janus-1.3B)

## 读完要能回答

1. 为什么理解和生成可能需要不同的视觉编码器？
2. Janus 的共享 Transformer 如何处理两条视觉输入路径？
3. 解耦视觉编码与统一 token 空间矛盾吗？
4. 生成解码器如何把离散视觉 token 还原成图像？
5. Janus-Pro 在数据和模型规模上改进了什么？

## 机制实验（本地可跑）

实现解耦视觉编码器：同一张 CIFAR-10 图像分别经过 understanding encoder 和 generation encoder，把两路 token 拼进共享 Transformer，验证两路梯度和输出 shape。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：27 · Show-o](../27-show-o/README.md) · [下一站：29 · 语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec →](../../02-audio/29-speech-recognition/README.md)
