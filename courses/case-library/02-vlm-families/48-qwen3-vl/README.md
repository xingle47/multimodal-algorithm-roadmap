# 48 · Qwen3-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Qwen3-VL Technical Report**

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

Qwen3-VL 是 Qwen 系列当时最新的多模态模型家族，重点看 interleaved-MRoPE、DeepStack、长上下文和推理模式。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

Qwen3-VL 是本课写作时 Qwen 系列最新的多模态模型家族，关键词包括 interleaved-MRoPE、DeepStack、256K 上下文、thinking 模式和 dense/MoE 两种规格。本课聚焦其中一个核心：DeepStack 的多层视觉特征融合；其余机制先建立概念，再在真实模型实验中验证。

## 1. 这课解决什么问题

普通 ViT 只把最后一层特征交给连接器，再送入语言模型。最后一层语义强，但边缘、纹理、小字和局部结构可能在深层被稀释；只取最后一层，细粒度信息容易丢失。Qwen3-VL 的 DeepStack 把视觉编码器多个深度的特征直接接入语言模型的不同层，让模型在不同抽象层级使用视觉信息。

另一个问题是长上下文：256K 的上下文窗口意味着模型可以容纳更多图像 token、视频帧和文档页，但注意力成本、KV cache 和推理延迟也随之上升。interleaved-MRoPE 则改进时空位置编码，服务长视频和空间定位；thinking 模式让模型在回答前显式推理，instruct 模式直接回答；dense 与 MoE 是两种容量/计算取舍。读完后应能解释 interleaved-MRoPE 如何同时建模空间和时间、DeepStack 为什么要融合多层特征、256K 上下文对图像/视频/文档的意义、instruct 与 thinking 的适用场景，以及 dense 与 MoE 如何选择。

## 2. 前置知识

需要理解 ViT 的层级特征：浅层保留边缘/纹理，深层语义更强；理解连接器（projector/MLP）如何把视觉特征映射到语言模型维度；理解 M-RoPE 的三轴位置编码（课程 46）和注意力复杂度。还要知道上下文窗口、KV cache、token 预算、自回归生成和思维链。MoE 部分需要知道“专家”与“路由”：每个 token 只激活部分专家，总参数量大但激活参数量小。

本课实现把 LLM 换成分类头，因此重点是 DeepStack 的融合公式和形状：每层特征 $(B,N,D)$，各自投影后加深度 embedding，再求和、LayerNorm。读者应能读懂 `DeepStackFusion` 的 `projs`、`level_embed` 和 `norm`，以及 `MiniQwen3VL` 如何收集两层特征。

## 3. 核心概念与公式

**DeepStack 融合。** 设第 $l$ 层视觉特征为 $F_l\in\mathbb{R}^{N\times D}$，共有 $L$ 层。DeepStack 对每层做线性投影 $P_l$，再加一个可学习的深度标记 $e_l$，然后融合：

$$
F_{\text{fused}} = \mathrm{LayerNorm}\left(\sum_{l=1}^{L}(P_l(F_l)+e_l)\right)
$$

本课 $L=2$，$F_1$、$F_2$ 都是 $(B,64,64)$，投影后仍为 $(B,64,64)$，$e_l$ 是 $(1,1,64)$ 的可学习向量，广播到每个 token。求和后 LayerNorm，再平均池化分类。这里的“深度标记”告诉模型这个特征来自浅层还是深层；没有它，不同层的特征混在一起，模型难以区分抽象层级。

**interleaved-MRoPE。** M-RoPE 把 head 维度切成 $t/h/w$ 三段，每段用自己的坐标旋转；interleaved-MRoPE 则把 $t/h/w$ 三个坐标按频率交错分配到 head 维度，使每个频段都同时包含时间、高度、宽度信息，而不是各占一段。这样能更充分地利用频率谱，对长视频的时间建模和图像的空间建模都更灵活。图像的时间坐标仍可取常数，视频的时间坐标随帧/时间戳变化；具体实现细节以技术报告为准。

**256K 上下文。** 上下文窗口是模型一次能处理的 token 总数。256K 意味着可以放入更多图像 token、视频帧或文档页，但注意力计算随序列长度增长，KV cache 也随长度增长。长上下文不是免费的：需要窗口注意力、token 合并、DeepStack、M-RoPE 等机制配合，还需要推理框架的显存管理。

**thinking 与 instruct。** instruct 模式直接给答案，延迟低、token 少，适合简单问答、OCR、格式转换；thinking 模式先输出推理过程再给答案，适合复杂推理、数学、多步定位，但 token 更多、延迟更高，也可能产生冗长或错误的推理。选择模式要看任务难度、延迟预算和评测指标，不能默认 thinking 一定更好。

**dense 与 MoE。** dense 模型每个 token 激活全部参数；MoE 模型每个 token 只激活部分专家，总参数量更大但激活参数量更小，通常能在相近计算下增加容量。代价是显存要容纳全部专家、路由和负载均衡更复杂、部署更麻烦。选择时要看显存、延迟、吞吐和精度，而不是只看总参数量。

## 4. 模型结构 / 算法流程与数据流

本课 `impl/core.py` 的数据流：

$(B,3,32,32)$ $\to$ `PatchEmbed`（$4\times4$ 卷积）$\to$ $(B,64,64)$

$\to$ 加可学习 `pos_embed`$(1,64,64)$ $\to$ $(B,64,64)$

$\to$ `TransformerEncoderLayer` $\times 2$：每层输出都收集到 `features` 列表

$\to$ `DeepStackFusion`：对每层做 `proj_i(feature_i) + level_embed_i`，求和后 $\mathrm{LayerNorm}$ $\to$ $(B,64,64)$

$\to$ 对 64 个 token 求平均 $\to$ $(B,64)$ $\to$ $\mathrm{LayerNorm}$ $\to$ $\mathrm{Linear}(64,10)$。

`PatchEmbed` 把 $32\times32$ 图像变成 $8\times8$ 网格、64 个 64 维 token。`DeepStackFusion` 用 `nn.ModuleList` 保存每层的线性投影，用 `level_embed` 保存深度标记，`forward` 中累加各层结果并归一化。`MiniQwen3VL` 的 `forward` 逐层前向，把每层输出 append 到 `features`，再调用融合、平均池化和分类头。

真实 Qwen3-VL 的 DeepStack 把 ViT 多个深度的特征经投影后注入 LLM 的不同层，而不是只把最后一层交给连接器；interleaved-MRoPE 在语言模型侧处理文本/图像/视频的位置；256K 上下文、thinking 模式和 dense/MoE 规格属于模型与推理配置。

## 5. 训练目标与推理流程

本课是 10 类分类，损失为交叉熵，优化器 AdamW、学习率 2e-3、weight_decay 1e-4、batch 64、15 epochs。`impl/results.md` 报告 83,530 个参数、最终 test_acc=0.4258、test_loss=1.7120；训练 loss 与测试 loss 有差距，小数据下仍过拟合。它验证了 64 个图像 token 经过两层 ViT encoder、两层输出被各自投影并加深度 embedding 后融合、最终分类的流程，不是 Qwen3-VL 的完整训练。

真实 Qwen3-VL 的训练涉及大规模多模态预训练、指令微调和推理模式训练；具体数据配比、损失和阶段以技术报告为准。推理时，图像/视频/文档先编码成视觉 token，经 DeepStack 注入 LLM；interleaved-MRoPE 提供时空位置；模型按 instruct 或 thinking 模式生成回答。长上下文任务还要做 token 预算、帧采样和显存管理；dense/MoE 版本的选择会影响延迟和显存。

从 Qwen2.5-VL 到 Qwen3-VL，升级点包括 interleaved-MRoPE、DeepStack、256K 上下文、thinking 模式和 dense/MoE 规格；这些升级分别对应时空位置、视觉细节、长输入、推理能力和容量/计算取舍。读后续模型时，可以把它们放在同一张“位置编码—视觉特征—上下文—推理模式—模型规格”的表里比较。

## 6. 关键设计取舍与常见误区

**DeepStack 不是模型集成。** 它不是训练多个模型再投票，而是把同一个 ViT 不同深度的特征投影、加深度标记后融合。浅层保留边缘/纹理，深层语义更强；融合让 LLM 同时使用不同抽象层级。层数不是越多越好：每多一层就多一次投影和注入，计算和显存上升，且浅层特征可能噪声更大。

**interleaved-MRoPE 不是三维绝对位置编码。** 它仍然旋转 $Q/K$，使注意力依赖相对位置；区别在于 $t/h/w$ 三个坐标在 head 维度上的分配方式。M-RoPE 分段、interleaved-MRoPE 交错，目标都是让时空位置进入注意力，但频率利用方式不同。不要把“交错”理解成“把三个坐标相加”。

**256K 不是免费容量。** 上下文越长，注意力、KV cache 和延迟越高；长视频还要抽帧，长文档还要分页/压缩。256K 的意义是“能放更多 token”，不是“所有 token 都同等重要”。实际系统仍要做 token 预算和检索/压缩。

**thinking 不是总比 instruct 好。** thinking 增加推理 token，适合复杂任务；简单任务用 thinking 可能更慢、更贵，甚至因过度推理而答错。评测时要同时看准确率、token 数和延迟，不能只看准确率。

**dense 与 MoE 不是“参数越多越好”。** MoE 总参数量大，但每个 token 只激活部分专家；显存要装下全部专家，路由和负载均衡也会带来工程复杂度。dense 更简单、延迟更可预测。选择要看部署约束。

**常见误区。** “DeepStack 就是把多层特征拼起来”不准确，本课是投影后加深度标记再求和；“interleaved-MRoPE 是绝对位置编码”错误；“256K 上下文就能理解任意长视频”忽略了抽帧和 token 预算；“thinking 模式一定更准”不成立；“MoE 参数量大所以一定更慢”也不对，激活参数和路由才是关键；“本课的 DeepStack 就是 Qwen3-VL 的完整 DeepStack”错误。

## 7. 与本课机制实验的对应

`impl/core.py` 的函数与机制对应：`PatchEmbed` 产生图像 token，`DeepStackFusion` 实现多层特征投影、深度标记、求和和 LayerNorm，`MiniQwen3VL` 串起两层 encoder、特征收集、融合、平均池化和分类。`impl/run.py` 的 `evaluate`、`main` 负责训练与测试。

`impl/results.md` 验证了：64 个图像 token 经过两层 ViT encoder；两层输出被各自投影并加深度 embedding 后融合；最终准确率 42.58%，高于随机 10%；训练 loss 与测试 loss 有差距，小数据下仍过拟合。

课程 README 的机制实验要求在 5090 上跑 Qwen3-VL-4B/8B Instruct，测试多图、长文档和视频，比较 instruct 与 thinking 模式的准确率、token 延迟和显存；显存不足时优先尝试量化版本。当前 `impl` 没有加载官方权重，也没有 interleaved-MRoPE、256K、thinking 或 MoE，因此这部分需要额外完成。可做的消融：去掉 DeepStack（只用最后一层）、改变融合层数、去掉 level embedding、把求和换成拼接、比较浅层/深层特征单独使用，观察准确率和训练稳定性。

## 8. 自测与论文阅读提示

合上材料回答：1）interleaved-MRoPE 如何同时建模空间和时间位置？2）DeepStack 为什么要融合 ViT 的多层特征？3）256K 上下文窗口对图像/视频/文档有什么意义？4）instruct 和 thinking 模式分别适合什么任务？5）dense 和 MoE 版本如何选择？6）DeepStack 与模型集成、interleaved-MRoPE 与三维绝对位置编码的区别是什么？

阅读 Qwen3-VL 技术报告（arXiv:2511.21631）时，先看整体架构和 interleaved-MRoPE，再看 DeepStack 的多层特征注入、256K 上下文、thinking 模式与 dense/MoE 规格，最后看多图、长文档、视频和推理评测。注意论文的模型规模、上下文长度和分数与本课 $32\times32$、两层 ViT 的 toy 实验不是同一量级。读完后用一段话说明：DeepStack 解决了“只取最后一层丢失细节”的什么问题，以及为什么长上下文还需要位置编码和 token 预算配合。官方代码与权重见 QwenLM/Qwen3-VL。

## 原始论文

- **标题**：Qwen3-VL Technical Report
- **作者**：Qwen Team
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2511.21631](https://arxiv.org/abs/2511.21631)
- **PDF**：[arxiv.org/pdf/2511.21631](https://arxiv.org/pdf/2511.21631)

## 官方资源

- [官方代码（QwenLM/Qwen3-VL）](https://github.com/QwenLM/Qwen3-VL)
- [官方 cookbooks](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)
- [官方权重（Qwen3-VL-8B-Instruct）](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)

## 学习仓库与补充资料

- [Qwen3-VL 官方示例](https://github.com/QwenLM/Qwen3-VL)
- [Qwen3-VL 官方 cookbooks](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks)

## 读完要能回答

1. interleaved-MRoPE 如何同时建模空间和时间位置？
2. DeepStack 为什么要融合 ViT 的多层特征？
3. 256K 上下文窗口对图像/视频/文档有什么意义？
4. instruct 和 thinking 模式分别适合什么任务？
5. dense 和 MoE 版本如何选择？

## 机制实验（本地可跑）

在 5090 上跑 Qwen3-VL-4B/8B Instruct，测试多图、长文档和视频；比较 instruct 与 thinking 模式的准确率、token 延迟和显存。若显存不足，优先尝试量化版本。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：47 · Qwen2.5-VL](../47-qwen2.5-vl/README.md) · [下一站：49 · InternVL →](../49-internvl/README.md)
