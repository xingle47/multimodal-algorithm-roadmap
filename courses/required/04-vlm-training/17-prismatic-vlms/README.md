# 17 · Prismatic VLMs

> M2 · VLM 架构与训练　｜　必修　｜　主论文：**Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models**

> **提示**：这篇是设计空间研究，核心是“实验方法”。本地实现重点是可控配置和可复现消融，不是复刻全部训练规模。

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

这篇论文用控制变量法系统比较视觉 backbone、像素预处理、projector、LLM 和训练数据，把“为什么 VLM 有效”从经验判断变成了有证据的设计空间研究。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

一个视觉语言模型（VLM）通常由视觉编码器、连接器（projector）和语言模型三块拼成，但“换哪个视觉 backbone、加多少视觉 token、把连接器做深、还是换更大的语言模型”这些选择常常混在一起实验，最后分不清收益来自哪里。Prismatic VLMs 把这件事做成了设计空间研究：在尽量一致的训练数据和评测协议下，系统改变视觉 backbone、像素预处理与分辨率、projector、语言骨干和数据配方，用控制变量法回答每个选择到底贡献多少。本课不追求复刻论文的大规模训练，而是抽出其中最容易在本地验证的一小块：固定语言骨干和数据预算，只改变 projector（线性或 MLP）与视觉 token 数（4、16、64），在 CIFAR 小样本上观察 loss、准确率与参数量如何变化。学完要能回答：视觉 backbone、像素预处理和 projector 各贡献多少；为什么控制变量实验比单纯堆参数更有价值；如何定义公平的 VLM 评测协议；视觉分辨率、token 数与语言模型规模之间如何权衡；如果只能改一个设计变量，应该改什么。

## 2. 前置知识

需要理解图像如何被切块（patchify）或卷积成 token、embedding 查表、自注意力与 Transformer 层、LayerNorm、残差连接、分类头与交叉熵，以及优化器、学习率和过拟合的基本含义。最好先学过 ViT 与 CLIP：ViT 把图像切成 patch 得到一串视觉 token，CLIP 用图文对比学习得到通用视觉表征。VLM 新增的核心是“把视觉 token 对齐到语言模型的维度”的连接器，以及“视觉 token 和文本 token 如何拼成一条序列”的组织方式。只要能读懂 PyTorch 张量的 shape、能理解 `nn.Conv2d`、`nn.Embedding`、`nn.TransformerEncoderLayer` 的前向计算即可。注意力 mask、位置编码和 `[CLS]` 读出是本节重点，若还不熟，可先回看 02、07、09 课。

## 3. 核心概念与公式

记图像为 $I\in\mathbb{R}^{3\times H\times W}$，batch 为 $B$。视觉编码器把图像变成 $K$ 个视觉 token：

$$
V=f_{\text{vision}}(I)\in\mathbb{R}^{K\times d_v}
$$

其中 $d_v$ 是视觉特征维度。projector 是一个可学习映射 $P:\mathbb{R}^{d_v}\to\mathbb{R}^{d_l}$，把视觉维度对齐到语言模型维度 $d_l$：

$$
H=P(V)\in\mathbb{R}^{K\times d_l}
$$

文本 prompt 经字符嵌入得到 $E\in\mathbb{R}^{L\times d_l}$，再用一个可学习的 [CLS] token 作为读出位，拼成序列

$$
S=[\text{CLS};H;E]\in\mathbb{R}^{(1+K+L)\times d_l}
$$

$S$ 送入语言 Transformer，最后取 [CLS] 位置的输出做分类：$\text{logits}=W\cdot\mathrm{Norm}(S_0)$，损失是交叉熵 $\mathcal{L}=-\log\mathrm{softmax}(\text{logits})_y$。本课如何控制视觉 token 数？`TokenCompressor` 先把 8×8 的特征图还原为 $(B,d_v,8,8)$，再自适应平均池化到 $(s,s)$（$s=\sqrt{K}$），最后展平成 $(B,K,d_v)$：$K=4$ 对应 $8\times8\to2\times2$，$K=16$ 对应 $4\times4$，$K=64$ 不压缩。这条公式说明一个重要事实：projector 只改变通道维度，池化才决定 token 数量的信息压缩率。$K$ 越大，保留的空间位置越多，但语言侧序列长度 $S$ 变长，自注意力的计算与显存开销按 $S^2$ 增长。控制变量法的核心是“一次只动一个因子”：数据、prompt 模板、优化器、语言骨干、训练步数和随机种子全部固定，只改变 projector 或 $K$，并报告同一指标；否则两个设计同时变化，就无法把差异归因到某一项。公平的评测协议还要求固定输入分辨率和推理方式，并同时报告参数量、准确率与失败样例。必须注意，本课的 loss 和 acc 是 CIFAR 分类的代理指标，不是真实 VLM 的生成质量。

## 4. 模型结构 / 算法流程与数据流

`PatchEmbed` 是一个 `Conv2d(3,128,kernel_size=4,stride=4)`：输入 $(B,3,32,32)$ 得到 $(B,128,8,8)$，再 `flatten(2)` 并转置为 $(B,64,128)$。`TokenCompressor` 在 $K<64$ 时把 8×8 网格做 `adaptive_avg_pool2d` 到 $(\sqrt{K},\sqrt{K})$，$K=64$ 时原样返回，输出 $(B,K,128)$。`LinearProjector` 是 `Linear(128,64)`；`MLPProjector` 是 `Linear(128,128)→GELU→Linear(128,64)`；两者都把 $(B,K,128)$ 投成 $(B,K,64)$。`MiniVLM` 用字符级 `nn.Embedding` 编码 prompt，加上可学习的 [CLS]（$(B,1,64)$），拼成 $[\text{CLS};\text{visual};\text{text}]$，再加可学习位置编码（长度上界 $1+64+32$）。padding mask 中 CLS 和视觉 token 恒为有效，文本按 `attention_mask` 屏蔽。随后是固定的 2 层 pre-norm `TransformerEncoderLayer`（$d_{\text{model}}=64$、4 头、FFN 宽度 128、dropout=0.1），最后取 [CLS] 经 LayerNorm 和 `Linear(64,10)` 输出 10 类。整个前向只改变 projector 与 $K$，其余模块与训练预算保持一致，这就是“可控配置”的工程形式。

## 5. 训练目标与推理流程

本课任务是用固定 prompt（"what is in this image?"，字符级）做 CIFAR-10 十分类，目标函数是交叉熵，而不是生成式下一 token 预测。数据为 2048 训练、512 测试；每个配置训练 5 个 epoch，batch=64，优化器 AdamW，学习率 2e-3。推理时把图像和同一 prompt 送入网络，取 [CLS] 的 10 维 logits 做 argmax。运行结果（results.md）显示：linear projector 在 $K=4,16,64$ 时 test_acc 分别为 0.3125、0.3223、0.3418，参数量 89,354；MLP projector 分别为 0.2441、0.2930、0.3125，参数量 93,514。两种 projector 的准确率都随 $K$ 增大而上升，说明在本任务里保留更多视觉位置信息比把连接器做深更有效；同时 MLP 多出约 4 千参数却没有带来收益。要强调这只是 5 个 epoch、小数据、小模型的受控消融，不能据此断言“线性 projector 永远更好”；论文的结论依赖更大规模训练和完整数据配方。计时也要谨慎：第一组配置包含 CUDA 初始化开销，不能用它来比较模型速度。

## 6. 关键设计取舍与常见误区

第一，视觉 token 数 $K$ 与序列长度、算力直接耦合：增加 $K$ 既保留细节又让 $\mathcal{O}(S^2)$ 的注意力变贵，实际部署需要按任务定 token 预算。第二，projector 容量并非越大越好：本课小数据下 MLP 反而略差，可能是更难优化或更容易过拟合，真实结论要匹配数据规模。第三，控制变量实验的结论有前提：要说明“在什么数据、什么训练预算、什么模型规模下成立”，否则不能外推。第四，评测协议要固定 prompt 模板、输入分辨率、训练步数、随机种子和评测公开集；只改模型的因素，否则小数点上的差异可能只是噪声。第五，把 [CLS] 当分类读出是本课的简化；真实 VLM 是让语言模型自回归生成回答。第六，可学习位置编码有长度上限，视觉 token 超过预分配长度会被截断或需要插值。第七，不能只看最终准确率，否则无法判断收益来自 projector、token 数还是语言骨干；应同时看 loss 轨迹、参数量和失败样例。如果只允许改一个变量，本课的证据会优先考虑增加视觉 token 数，因为它在两种 projector 下都稳定带来提升；但这仍是在当前小任务上的经验，迁移到目标数据时要重新验证。

## 7. 与本课机制实验的对应

机制实验在 `impl/core.py`：`PatchEmbed` 对应视觉 backbone 的 patch 化，`TokenCompressor` 对应视觉 token 预算，`LinearProjector` 和 `MLPProjector` 对应连接器选择，`MiniVLM` 把三者与固定语言骨干串起来，最后用 `head` 做十分类。`impl/run.py` 枚举 projector（linear、mlp）× visual_tokens（4、16、64）共 6 种配置，固定 seed、数据、优化器与语言 Transformer，只改关心的两个维度；`impl/results.md` 记录每种配置的 test_loss、test_acc 与参数量。最值得记录的失败样例是 MLP+$K=4$，test_acc 只有 0.2441，低于同 token 数下 linear 的 0.3125；另一个现象是 MLP 参数量更多（93,514 对 89,354）却没有收益。这正好对应 README 的“读完要能回答”：控制变量的价值、token/分辨率/LLM 规模权衡、公平协议、只改一个变量。想继续做消融，可以固定 $K=16$ 只切换 projector，或固定 linear 只切换 $K$，确认单因子变化带来的差值，并至少保存一个失败样例和一次可复跑日志。

## 8. 自测与论文阅读提示

合上讲义，先用一句话回答 README 的五个问题，并说明每个结论需要什么规模的数据才能成立。然后读 Prismatic VLMs（arXiv:2402.07865）：重点看它的设计空间表（视觉 backbone、预处理与分辨率、projector、LLM、数据配方）以及“固定预算比较”的实验方法，而不是只背结论。对照官方仓库 TRI-ML/prismatic-vlms 的配置接口，理解“可控配置”在工程上如何实现。可以动手做三个消融：把 $K$ 固定为 16 只换 projector；改变 patch 大小或输入分辨率验证视觉信息的作用；更换 prompt 模板检验评测是否稳健。自测要能用形状 $(B,K,128)\to(B,K,64)$ 和序列长度 $1+K+L$ 解释显存与计算如何随 $K$ 增长，能解释为什么线性 projector 在小预算下可能占优但不应外推，并能说明本实验与真实 VLM 训练的差异：没有 LLM 生成、数据仅 CIFAR、训练预算极小。读论文时把“结论”和“前提条件”分开记，这正是本课训练的研究习惯。

## 原始论文

- **标题**：Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models
- **作者**：Siddharth Karamcheti, Suraj Nair, Ashwin Balakrishna, Percy Liang, Thomas Kollar, Dorsa Sadigh
- **发表**：ICML 2024（2024）
- **arXiv**：[abs/2402.07865](https://arxiv.org/abs/2402.07865)
- **PDF**：[arxiv.org/pdf/2402.07865](https://arxiv.org/pdf/2402.07865)

## 官方资源

- [官方代码（TRI-ML/prismatic-vlms）](https://github.com/TRI-ML/prismatic-vlms)
- [官方代码说明](https://github.com/TRI-ML/prismatic-vlms#usage)

## 学习仓库与补充资料

- [Prismatic VLMs 官方仓库](https://github.com/TRI-ML/prismatic-vlms)
- [PaliGemma / LLaVA-1.5 的对照基线](https://github.com/haotian-liu/LLaVA)

## 读完要能回答

1. 视觉 backbone 的选择、像素预处理和 projector 分别贡献多少？
2. 为什么控制变量实验比单纯堆参数更有价值？
3. 如何定义公平的 VLM 评测协议？
4. 视觉特征分辨率、token 数与语言模型规模之间如何权衡？
5. 如果你只能改一个设计变量，应该改什么？

## 机制实验（本地可跑）

实现一个最小 VLM 配置器：同一个语言骨干下比较 linear projector、MLP projector 和不同视觉 token 数；用 CIFAR-10 小样本做固定预算消融，记录 loss 和准确率。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：16 · LLaVA-1.5](../16-llava-1.5/README.md) · [下一站：18 · What Matters When Building VLMs →](../18-what-matters-vlm/README.md)
