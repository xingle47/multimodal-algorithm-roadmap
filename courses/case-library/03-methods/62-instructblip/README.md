# 62 · InstructBLIP

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning**

> **提示**：InstructBLIP 的完整权重较大；4090/5090 单卡上务必用 QLoRA/量化推理，本课首先跑通结构和单 batch 前向。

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
- [原始论文详解](paper/README.md)

## 为什么读它

InstructBLIP 把 BLIP-2 的 Q-Former 改成 instruction-aware：文本指令不仅进入 LLM，也参与 Q-Former 的 query 生成，是视觉指令微调从“能对话”走向“能遵循任务”的关键一步。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

InstructBLIP 把 BLIP-2 的 Q-Former 改成 instruction-aware：文本指令不只是送入 LLM，也参与 Q-Former 的 query 生成。它的目标是让模型根据任务描述“有选择地看”图像，而不是对所有下游任务给出同一套视觉 token。课程问题包括：instruction-aware Q-Former 与 BLIP-2 差在哪里；指令如何影响 query；instruction tuning 如何改变模型对任务描述的依赖；query 数与视觉 token 数如何权衡；训练数据和评测有什么特点。

## 2. 前置知识

需要自注意力、交叉注意力、掩码注意力、残差与 LayerNorm，以及 BLIP-2 的基本思路：用一组可学习 query 从冻结的视觉编码器里抽取少量视觉特征，再交给冻结的 LLM。还要知道指令微调是把“任务文本+输入+期望回答”统一成格式，并对回答区间计算损失。

## 3. 核心概念与公式

设 $Q\in\mathbb{R}^{Q\times d}$ 为可学习 query（本课 $Q=8$，$d=64$），$V\in\mathbb{R}^{N\times d}$ 为图像 token（$N=64$），$T\in\mathbb{R}^{L\times d}$ 为指令 token。一个 block 依次计算：

$$
\begin{aligned}
Q_1&=Q+\mathrm{MHA}(\mathrm{LN}(Q),\mathrm{LN}(Q),\mathrm{LN}(Q)),\\
Q_2&=Q_1+\mathrm{MHA}(\mathrm{LN}(Q_1),V,V),\\
Q_3&=Q_2+\mathrm{MHA}(\mathrm{LN}(Q_2),T,T;\ \text{padding mask}),\\
Q_4&=Q_3+\mathrm{FFN}(\mathrm{LN}(Q_3)).
\end{aligned}
$$

MHA 是缩放点积注意力；第三次注意里 query 作为 $Q$，指令 token 作为 $K/V$，padding 被屏蔽。输出 $Q_4\in\mathbb{R}^{Q\times d}$，即 $Q$ 个 instruction-aware query。本课 `core.py` 正是按该顺序实现。官方 InstructBLIP 的实现则把指令 token 与 query token 拼在一起送入 Q-Former 的自注意力（指令更早参与 query 与图像的交互）；本课用独立的指令交叉注意力模拟同一意图，属于教学简化。

Q-Former 输出经投影后交给 LLM。指令微调阶段通常冻结视觉编码器与 LLM，只训练 Q-Former 和投影层（具体配置以官方为准）；生成任务在答案区间计算交叉熵，指令区间不计损失。

## 4. 模型结构 / 算法流程与数据流

数据流：图像 $(B,3,32,32)$ → `PatchEmbed` 的 Conv2d(3→64,k=4,s=4) → 64 个 $(B,64)$ token；指令字符序列 $(B,L)$ → `instruction_embedding` → $(B,L,64)$；8 个可学习 query $(1,8,64)$ 扩展为 $(B,8,64)$，经 2 层 `InstructionAwareBlock`，每层依次做 query 自注意力、query→图像交叉注意力、query→指令交叉注意力、FFN 残差；输出 $(B,8,64)$，取均值 $(B,64)$。`MiniInstructBLIP` 再经 `class_head` 得 $(B,10)$ 与 `binary_head` 得 $(B,2)$。参数量 139,724。真实系统是视觉编码器、Q-Former、LLM 三件套，指令同时影响 Q-Former 的视觉抽取和 LLM 的生成。

## 5. 训练目标与推理流程

本课训练 600 steps，每步在两个任务间交替：任务 0 用 `what is the exact class?` 做 10 类，任务 1 用 `is this an animal or a vehicle?` 做 2 类；两个头分别用交叉熵。`impl/README.md` 报告 10 类准确率 0.3633、二分类 0.8320，同一批 64 张图在两条指令下 query 表示的平均绝对差为 0.037232。真实 InstructBLIP 先做 BLIP-2 式预训练，再做指令微调，推理时把图像、指令送入 Q-Former 产生视觉 token，与文本一起交给 LLM 自回归生成。

## 6. 关键设计取舍与常见误区

第一，query 数量是信息瓶颈：Q 少则 LLM 端 token 少、成本低，但可能漏掉细节；Q 多则保真但计算增加。第二，本课证明 $\mathrm{query\_diff}>0$，说明同一图像面对不同指令确实产生不同视觉表示；但这不等于准确率一定提升，仍需用下游指标检验。第三，二分类 83.2% 高于 10 类，主要是任务更容易且动物类占多数，不能说明 Q-Former 对二分类“更懂”。第四，官方实现与本地 lab 的指令交互位置不同（前者拼入 Q-Former 自注意力，后者用交叉注意力），比较时不要把结构差异误当能力差异。第五，instruction tuning 依赖数据格式与指令多样性，不能只换一句 prompt 就期待泛化。第六，若去掉 instruction cross-attention，query 将只依赖图像和可学习参数，指令只能通过最后分类头施加影响，这与 InstructBLIP 的设计本意不同。第七，冻结图像编码器和 LLM 是为了在有限显存下高效训练可插拔的 Q-Former，但也限制了视觉表征和语言建模的适配能力。

## 7. 与本课机制实验的对应

`core.py` 的 `InstructionAwareBlock` 组合四种子层；`InstructionAwareQFormer` 管 query 与层堆叠；`MiniInstructBLIP.encode_queries` 返回 Q 个 query，`forward` 同时输出两个任务的 logits。`run.py` 在 CIFAR-10 tiny 上交替任务训练，并比较同一批图在两条指令下的 query 差异。可做的消融：去掉指令交叉注意力、把指令换成常量、只用一个任务、把 query 数改为 4 或 16；失败样例可记录当两条指令几乎同义时 query_diff 很小，或任务混淆导致两个头互相干扰。

## 8. 自测与论文阅读提示

回答 README 的六问：BLIP-2 与 InstructBLIP 的 Q-Former 区别；指令通过哪次注意力影响 query；去掉 instruction cross-attention 会怎样；同一图像不同指令为何应产生不同 query；双任务实验如何证明指令被使用；真实 InstructBLIP 为何冻结图像编码器与 LLM。读 arXiv:2305.06500 时，先看 instruction-aware Q-Former 的结构图与指令注入方式，再看指令数据混合、held-in/held-out 评测和消融，最后看与 BLIP-2 的对比。结合本地 `code/LAVIS` 的 `blip2_t5_instruct.py` 与 `blip2_vicuna_instruct.py`，核对 `qformer_text_input` 打开时指令如何进入 Q-Former、输出为何取前 query 个数对应的位置。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning
- 作者：Wenliang Dai, Junnan Li, Dongxu Li, Anthony Meng Huat Tiong, Junqi Zhao, Weisheng Wang, Boyang Li, Pascale Fung, Steven Hoi
- 发表：NeurIPS 2023（2023）
- arXiv：<https://arxiv.org/abs/2305.06500>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

InstructBLIP 针对通用视觉语言模型的指令微调问题。BLIP-2 通过 Q-Former 从冻结的视觉编码器中抽取少量查询特征，再接冻结的语言模型，在多种视觉任务上表现不错，但它的视觉特征是任务无关的：同一张图不管用户问什么，Q-Former 抽取的查询基本一样。这带来两个问题：一是模型无法根据指令有选择地关注图像中相关的区域或属性；二是当指令微调数据覆盖多种任务时，统一的视觉表示可能不足以支撑不同任务。InstructBLIP 要解决的是让视觉特征抽取本身感知指令，并评估这种设计在未见过的任务上的泛化能力。

### 2. 核心贡献

论文贡献包括：提出指令感知的 Q-Former，把文本指令与可学习查询一起送入 Q-Former，使查询在视觉交叉注意力之前就受到指令调制；构建覆盖多种任务的指令微调数据，从公开数据集中整理出 26 个数据集，其中 13 个用于训练（held-in），13 个用于零样本评测（held-out）；在冻结视觉编码器和语言模型的前提下，只训练 Q-Former，验证这种高效率训练能否获得强零样本迁移；系统比较不同语言模型主干、不同指令注入方式以及有无指令微调的差异，并在零样本任务上优于 BLIP-2 等方法。

### 3. 方法与结构

结构上，InstructBLIP 沿用 BLIP-2 的三件套：图像编码器、Q-Former、语言模型。图像编码器冻结，输出视觉 token $V$；Q-Former 维护 $Q$ 个可学习查询，先做自注意力，再做查询到图像的交叉注意力，最后经前馈网络输出视觉摘要。区别在于，指令 token $T$ 与查询一起参与 Q-Former 的自注意力，因此查询在计算视觉交叉注意力之前就已经知道要问什么。简化的计算顺序可以写成
$$ Q_1=Q+\mathrm{MHA}\big(\mathrm{LN}([Q;T])\big), $$
$$ Q_2=Q_1+\mathrm{MHA}\big(\mathrm{LN}(Q_1),\,\mathrm{LN}(V)\big), $$
$$ Q_3=Q_2+\mathrm{FFN}\big(\mathrm{LN}(Q_2)\big). $$
其中方括号表示序列拼接，$\mathrm{MHA}$ 是带缩放的点积注意力。论文沿用 BLIP-2 的 32 个查询，本地教学实验则用更小的数量做简化。输出经投影送入冻结的语言模型。训练目标是标准的下一 token 预测，但损失只在答案部分计算：
$$ \mathcal{L}=-\sum_{t}\log p(y_t\mid y_{<t},\text{image},\text{instruction}). $$
指令不是简单放在最后当提示，而是参与视觉特征的抽取，这是 InstructBLIP 与 BLIP-2 的本质差别。

### 4. 数据、训练与实验设置

指令微调数据由 26 个公开数据集整理而来，任务类型覆盖图像描述、视觉问答、视觉推理、场景理解等；作者把其中 13 个作为 held-in 用于训练，另外 13 个作为 held-out 仅用于零样本评测，用这种划分检验模型是否能迁移到未见过的新任务。数据被统一转换成“指令加输入加答案”的格式，模型只在答案上计算损失。训练时冻结图像编码器和语言模型，只更新 Q-Former，这使显存需求和训练成本远低于全参数微调。作者比较了 Flan-T5-XL、Flan-T5-XXL 与 Vicuna 等不同语言模型主干，也对比了 BLIP-2 及此前的指令式视觉语言模型。

评测分两部分：held-in 数据集上微调后的性能，以及 held-out 数据集上的零样本性能；此外还有人工评估，看模型是否真正遵循指令而不是只生成套话。基线包括 BLIP-2、LLaVA、MiniGPT-4 等，比较既看自动指标，也看指令跟随的定性结果。

从评测结构看，作者把“在见过的任务上微调后更强”和“在没见过的任务上零样本迁移”分开报告，前者说明指令微调能提升能力，后者说明指令感知特征具有泛化性。与后来以大规模对话数据为主的指令微调相比，InstructBLIP 的数据规模较小、任务边界更清楚，因此更适合用来分析指令与视觉特征之间的耦合。

### 5. 主要结果与证据

论文报告的主要结果是：指令感知 Q-Former 在 13 个 held-out 数据集上取得优于 BLIP-2 的零样本结果，说明指令信息进入视觉特征抽取后，模型能更好地把问题与图像内容对应起来；在 held-in 数据集上微调后，也保持与更大模型相比具有竞争力的结果。消融显示，去掉指令注入、把指令只交给语言模型、或改变查询数量都会影响效果；指令的多样性和数据配比同样重要。另一个发现是，指令微调后的模型对提示更敏感：同样的图像，换一种问法，Q-Former 抽出的视觉特征会变化，模型也能给出不同侧重点的回答。

这些结果的意义在于：它把“指令微调”从语言模型扩展到视觉特征抽取环节，证明了视觉特征也可以任务条件化。需要说明的是，零样本指标的提高并不等于开放对话能力，论文的评测很多仍是标准视觉任务，不能直接外推到所有指令场景。

### 6. 局限与影响

局限方面：Q-Former 的查询数是一个信息瓶颈，查询太少会漏掉细节，查询多又增加语言模型端成本；视觉编码器与语言模型被冻结，限制了视觉表示和生成策略的适配；指令微调数据来自现有数据集，其任务分布、标注风格和偏差会被模型继承；模型仍可能出现幻觉，尤其在需要精确计数或细粒度定位时。指令感知 Q-Former 让视觉特征依赖指令，但也让同一图像在不同问题下得到不同特征，带来可解释性和缓存复用上的新问题。

影响方面，InstructBLIP 把“指令感知连接器”引入视觉语言模型，后续的 Q-Former 系列和多模态指令微调工作都参考了这一思路；它也明确了“冻结大模型、只训练轻量连接器”的高效路线。对工程实践而言，它提醒我们：连接器的信息瓶颈和指令注入方式，往往比单纯扩大语言模型更能决定多任务表现。

### 7. 阅读路线与思考题

建议先读摘要与引言，弄清 BLIP-2 的不足与指令感知的动机；再读 Q-Former 结构图，重点看指令 token 是在哪一步进入、如何改变查询；然后读 26 个数据集的 held-in 与 held-out 划分及指令模板；接着看消融与不同语言模型主干的结果；最后读指令跟随的人工评估与局限，并对照原始 BLIP-2 论文。

思考题：（1）BLIP-2 的 Q-Former 与 InstructBLIP 的指令感知 Q-Former 差别在哪里？（2）指令通过哪一次注意力影响视觉查询，而不仅仅影响最终生成？（3）去掉指令注入、只把指令作为生成条件，会损失什么能力？（4）held-in 与 held-out 的划分如何检验迁移，为什么不能只报告微调后的分数？（5）如果要在自己的任务上使用 InstructBLIP，连接器容量、冻结策略和指令数据应如何取舍？

## 官方资源

- [官方代码（LAVIS / InstructBLIP）](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip)
- [官方权重（InstructBLIP Vicuna-7B）](https://huggingface.co/Salesforce/instructblip-vicuna-7b)
- [官方权重（InstructBLIP Flan-T5-XL）](https://huggingface.co/Salesforce/instructblip-flan-t5-xl)

## 学习仓库与补充资料

- [LAVIS 仓库](https://github.com/salesforce/LAVIS)
- [InstructBLIP 项目说明](https://github.com/salesforce/LAVIS/tree/main/projects/instructblip)

## 读完要能回答

1. InstructBLIP 的 instruction-aware Q-Former 与 BLIP-2 的 Q-Former 差在哪里？
2. 指令文本如何影响视觉 query 的产生？
3. 为什么说 instruction tuning 改变了模型对任务描述的依赖？
4. Q-Former 的 query 数与视觉 token 数如何权衡？
5. InstructBLIP 的训练数据和评测方式有什么特点？

## 机制实验（本地可跑）

实现 instruction-aware Q-Former：同一个图像配不同文本指令时，用指令嵌入调制可学习 query，检查不同指令产生的 query 表示确实不同。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：61 · ImageBind](../61-imagebind/README.md) · [下一站：63 · Cambrian-1 →](../63-cambrian-1/README.md)
