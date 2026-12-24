# 26 · Florence-2

> G · 生成模型（选修）　｜　选修　｜　主论文：**Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks**

> **提示**：Microsoft 没有单独维护的 Florence-2 PyTorch 训练仓库；官方权重和 PyTorch 推理实现由 Hugging Face Transformers 提供。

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

Florence-2 用统一 seq2seq 模型和任务 prompt 处理 caption、检测、分割、OCR 等多任务，是“一个模型多种视觉任务”的代表。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Florence-2 的目标是用一个统一的视觉-语言 seq2seq 模型处理多种视觉任务：图像描述、目标检测、指代表达分割、OCR 等。传统做法是为每个任务设计专用头（分类头、检测头、分割头），维护多套输出格式与损失。Florence-2 把“任务”本身编码成输入文本中的任务 prompt，把不同任务的输出都转成统一的 token 序列，再由同一个 decoder 自回归生成；模型只学一套词表和序列建模。本课重点：prompt 如何切换任务，检测框/分割/OCR 如何用文本 token 表示，统一输出格式相对多头的好处，任务 token 的形式，以及限制。机制实验在 CIFAR-10 上用 `<CLS>` 和 `<DESC>` 两个任务 token，验证同一个 image encoder 和 decoder 能根据 token 生成不同长度和结构的序列。

## 2. 前置知识

需要 seq2seq/encoder-decoder 框架：图像 encoder 输出 memory，decoder 通过 cross-attention 读 memory，并用 causal self-attention 逐步生成 token；需要 teacher forcing、交叉熵、teacher forcing 时 decoder 输入右移、因果 mask 的含义；需要 embedding、位置编码和 Transformer 基本结构。也要知道视觉 patch embedding，以及 token 化：文本 token 和特殊 token 在词表中都是整数 id。

## 3. 核心概念与公式

设图像编码器输出 memory $M\in\mathbb{R}^{B\times N\times D}$，$N$ 是视觉 token 数。decoder 输入 token 序列 $Y_{\mathrm{in}}\in\mathbb{Z}^{B\times L}$，embedding 后加位置编码得到 $H_0\in\mathbb{R}^{B\times L\times D}$。每层 decoder 先做 causal self-attention（位置 $i$ 只能看 $0,\dots,i$），再做 cross-attention（query 来自 decoder，key/value 来自 $M$），最后 FFN。输出 logits $Z\in\mathbb{R}^{B\times L\times V}$，$V$ 是词表大小；对目标序列 $Y\in\mathbb{Z}^{B\times L}$ 计算

$$
L=-\sum_{b,l}\log\mathrm{softmax}(Z_{b,l})[Y_{b,l}]
$$

Florence-2 的任务 prompt 是词表中的特殊/任务 token，放在 decoder 输入开头；输出序列按任务使用不同格式：caption 是文本 token；检测用描述和位置坐标 token 的交替序列（坐标由量化后的若干 token 表示）；分割用多边形/区域 token 序列；OCR 用文本 token。重点不在于坐标的具体编码细节，而在于“所有输出都进入同一词表、由同一 decoder 自回归生成”。因此任务切换只需改输入前缀，不需要切换网络分支；解码时从任务 token 开始，每一步取 $\arg\max$ 或采样下一个 token，直到 EOS 或最大长度。

本课的最小化版本把词表缩到 16：0=PAD、1=EOS、2=CLS_TASK、3=DESC_TASK、4..13 是 10 个类别词、14=animal、15=vehicle。`<CLS>` 训练时 decoder 输入 `[CLS, class]`、目标 `[class, EOS]`；`<DESC>` 输入 `[DESC, group, class]`、目标 `[group, class, EOS]`。也就是说同一个 decoder 在不同 prompt 下产生不同长度序列：`<CLS>` 输出 1 个 class token 再 EOS，`<DESC>` 先输出 group 再 class 再 EOS。注意这里的“描述”是结构化的词级 token，不是自然语言句子；它是论文统一 token 框架的教学简化。论文中的任务 prompt 由任务名或特殊 token 组成，不同任务使用不同模板；模板与输出词表是模型约定的一部分，改变它们会影响同一模型的表现。理解这一点，才能解释为什么统一 seq2seq 模型在推理时必须严格匹配训练时的 prompt 格式。

## 4. 模型结构 / 算法流程与数据流

`PatchEncoder` 用 $4\times4$ 卷积（stride=4）把 $(B,3,32,32)$ 变成 $(B,64,64)$，即 64 个视觉 token；`MiniFlorence2` 的 `token_embedding`（词表 16，$D=64$）和 `pos_embedding`（max_len=8）给 decoder 输入编码；`nn.TransformerDecoder` 两层，`norm_first=True`，使用 causal mask，把视觉 token 作为 memory 做 cross-attention；最后 Linear 输出 $(B,L,16)$。数据流是：图像→memory；任务 token 序列→decoder→logits→交叉熵；生成时只给 task token，逐步 $\arg\max$，拼回前缀。论文的完整 Florence-2 使用更大的视觉 backbone、更丰富的任务 prompt 和完整词表；本课是同一思想的最小验证。

## 5. 训练目标与推理流程

训练是序列交叉熵，teacher forcing 下 decoder 输入是“任务 token + 已经见到的目标 token”，目标右移一位；`make_task_batch` 交替构造两个任务。batch=64、8 个 epoch、AdamW lr=2e-3。推理时 `generate` 从 `[task_token]` 开始，每步前向得到 logits，只取最后一个位置 argmax，拼到序列末尾，固定 `max_new_tokens`。评估的四个指标：`class_acc` 第一个生成 token 是否为类别 token，`class_seq` 是否生成 `[class, EOS]`，`desc_pair` 是否生成 `[correct_group, correct_class]`，`desc_seq` 是否完整生成 `[group, class, EOS]`。这些指标检查任务切换和序列结构，不等价于在真实检测/分割任务上的精度。

## 6. 关键设计取舍与常见误区

第一，统一词表使不同任务共享视觉表示和解码能力，代价是输出序列会变长：检测框坐标和分割多边形需要很多 token，解码更慢，且坐标量化会带来精度损失。第二，任务 prompt 不是“外部开关”：它只是输入前缀，所以 prompt 的写法、token 顺序和训练分布会影响结果；训练时没见过某种 prompt 格式，推理就可能不稳。第三，多头 vs 统一序列：多头让每个任务有专用损失和解码方式，结构简单、输出紧凑；统一序列让数据和任务共享参数、更容易扩展到新任务，但需要精心设计 token 格式和词表。第四，因果 mask 是必需的：否则训练时 decoder 能看到未来目标 token，标签泄漏，训练损失很低但推理生成崩坏。第五，cross-attention 和 self-attention 分工不同：cross-attention 让每个输出位置读取图像记忆，self-attention 保证已生成文本的一致性。第六，Florence-2 的限制：依赖大规模视觉-语言预训练；坐标是离散量化表示，精度受词表和序列长度限制；长输出任务（分割/检测）解码成本高；通用 caption 与结构化定位之间可能存在任务冲突。第七，本课只验证了 `<CLS>`/`<DESC>` 和词级结构化描述，没有检测框、分割 mask、OCR 字符和自然语言 caption，不能把 toy 准确率当作 Florence-2 真实能力。

## 7. 与本课机制实验的对应

`PatchEncoder`、`MiniFlorence2.encode_image/decode/forward/generate` 对应上述结构；`make_task_batch` 在 `run.py` 里构造两个任务的输入目标。结果：`params=106,448`、`vocab=16`、`task_tokens=(CLS=2,DESC=3)`；8 个 epoch 后 `class_acc=0.3203`、`class_seq=0.3203`、`desc_pair=0.3340`、`desc_seq=0.3340`，说明同一个 decoder 能在不同任务 token 下生成不同结构，但 10 类分类在 2048 张 CIFAR 子集和小模型上仍较难；desc 的首个 group 只有 2 类，相对容易，class token 是 10 类难点。与论文差异见 `impl/README.md`：本课用小型 PatchEncoder、词级输出 token 和 16 词表，没有真实检测/分割/OCR 数据，任务序列长度和描述形式均为教学简化。

## 8. 自测与论文阅读提示

合上讲义回答 README 的五个问题：prompt 如何切换任务；统一 seq2seq 输出如何表示 caption、检测框、分割和 OCR；为什么统一输出格式比多头更适合多任务；任务 prompt/任务 token 的表示方式；Florence-2 的限制。阅读《Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks》（arXiv:2311.06242），重点看任务 prompt 设计、统一输出格式、预训练数据组成和消融；再对照 Hugging Face Transformers 的 Florence-2 实现（见 README 的官方实现链接），比较本课的 decoder-only cross-attention 与官方 seq2seq 的差异。可以做的消融是去掉 causal mask、把 `<DESC>` 换成 `<CLS>` 输入、或把词表扩大，观察序列格式和训练难度；读论文时注意区分“统一表示”的收益与长序列、坐标量化带来的代价。

## 原始论文

- **标题**：Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks
- **作者**：Bin Xiao, Haiping Wu, Weijian Xu, Xiyang Dai, Houdong Hu, Yumao Lu, Michael Zeng, Ce Liu, Lu Yuan
- **发表**：CVPR 2024（2024）
- **arXiv**：[abs/2311.06242](https://arxiv.org/abs/2311.06242)
- **PDF**：[arxiv.org/pdf/2311.06242](https://arxiv.org/pdf/2311.06242)

## 官方资源

- [官方权重（Florence-2-base）](https://huggingface.co/microsoft/Florence-2-base)
- [官方技术文档（Hugging Face Florence-2）](https://huggingface.co/docs/transformers/en/model_doc/florence2)
- [官方实现路径（Transformers Florence-2）](https://github.com/huggingface/transformers/tree/main/src/transformers/models/florence2)

## 学习仓库与补充资料

- [Transformers Florence-2 文档](https://huggingface.co/docs/transformers/en/model_doc/florence2)
- [Florence-2 模型卡](https://huggingface.co/microsoft/Florence-2-base)

## 读完要能回答

1. Florence-2 如何用文本 prompt 切换视觉任务？
2. seq2seq 输出如何同时表示 caption、检测框、分割和 OCR？
3. 为什么统一输出格式比多个任务头更适合多任务？
4. 任务 prompt/任务 token 的表示方式是什么？
5. Florence-2 的限制在哪里？

## 机制实验（本地可跑）

实现任务 prompt token + 简单 seq2seq 头：给定不同 task token，在 CIFAR-10 小样本上分别做分类/描述式输出，验证任务切换。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：25 · Flow Matching、Rectified Flow 与 DiT](../25-flow-matching-dit/README.md) · [下一站：27 · Show-o →](../27-show-o/README.md)
