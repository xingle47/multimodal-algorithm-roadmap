# 73 · InstructBLIP 知识点与原理讲解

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
