# 34 · 长视频理解：视觉 token 压缩、时间定位与长上下文

> V · 视频（选修）　｜　选修　｜　主论文：**LongVILA: Scaling Long-Context Visual Language Models for Long Videos**

> **提示**：本课与第 33 课 Video-LLaVA 的关系是“基础视频 VLM → 长视频 token 预算”；不要只调框架的 max_frames 而不分析信息丢失。

## 先修

32 · 视频时序建模：Tubelet、时空 Attention、VideoMAE、15 · LLaVA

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

长视频的根本矛盾是：想看得更全就要更多帧，更多帧就产生更多视觉 token，最终撞上上下文和显存。长视频算法就是围绕采样、token 压缩、时序位置、memory 和评测的一揽子设计。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

长视频要覆盖更长时间范围，就要抽更多帧；每帧又会产生 patch token，于是 token 数、显存和上下文同时膨胀。更麻烦的是，很多问题需要跨几十秒甚至几分钟比较事件，单靠“均匀抽几帧”会丢掉关键细节。本课围绕一条主线：在固定 token 预算下，如何采样、压缩、表示时间、维护记忆，并正确评测“模型到底看见了什么”。

## 2. 前置知识

- 视频 token 化：每帧图像切 patch，得到 $(T,P,D)$，其中 $P=(H/p)(W/p)$。
- 自注意力与 KV cache：$N$ 个 token 的注意力矩阵是 $N\times N$；解码时缓存历史 $K/V$。
- 位置编码：正弦 ($\sin/\cos$) 或可学习 embedding，用来注入顺序。
- 压缩方法：池化、top-k 选择、交叉注意力、Perceiver 式 query 压缩。
- 评估：准确率、检索/定位、延迟，以及“信息是否存在”的诊断。

## 3. 核心概念与公式

视觉 token 数 $N_{\mathrm{vis}}=T\times(H/p)\times(W/p)=T\cdot P$。若模型 28 层、$\mathrm{hidden}=3584$、fp16，则视觉 token 的 KV cache 约为 $2\times28\times3584\times2\times N_{\mathrm{vis}}$ 字节（$K$ 与 $V$ 各一份），run.py 用这个公式估算 MB。预算 $B$ 下，常见压缩方式有：

1. 均匀采样：均匀取 $B/P$ 帧，每帧保留 $P$ 个 patch；
2. 关键帧：按帧的显著性/能量取 top-k；
3. 空间池化：每帧 $P$ 个 patch 平均成 1 个 token，再取 $B$ 帧；
4. 时间池化：把 $T$ 帧分成 $B/P$ 组，组内平均；
5. query/Perceiver 压缩：用 $M=B$ 个可学习 query 对全部 $N_{\mathrm{vis}}$ 个 token 做交叉注意力，输出 $(B,M,D)$。

时间位置编码常用 $e(t)=[\sin(\omega_k t),\cos(\omega_k t)]$（不同频率 $k$），或可学习的时间 embedding。流式记忆 $m\in(B,S,D)$ 对块 $c\in(B,K,D)$ 做读入 $r=\mathrm{Attention}(q(m),k(c),v(c))$，再加门控更新 $m'=g\odot m+(1-g)\odot r$，$g=\sigma(W[m;r])$。压缩后的 token 还必须保留“时间可辨识性”：如果 reader 只看到一组无时间标记的 patch，它无法区分“先开门再进人”和“先进人再开门”。因此时间编码、时间 token 或帧桶位置至少要有一种进入阅读器。

## 4. 模型结构 / 算法流程与数据流

本课合成视频形状为 $(N,T,8,8)$，$N=512/256$，$T=32$（流式实验 $T=64$）；FrameEncoder 用 $4\times4$ 卷积把每帧变成 $2\times2=4$ 个 patch token，得到 $(B,T,P,D)$。经正弦时间编码后：

- uniform/keyframe：输出 $(B,\mathrm{Budget},D)$，$\mathrm{Budget}\in\{8,16,32\}$；
- spatial_pool：每帧聚合为 1 个 token，输出 $(B,\mathrm{Budget},D)$；
- temporal_pool：按时间组求均，输出 $(B,\mathrm{Budget},D)$；
- perceiver：$M$ 个 query 与展平后的全部 token 做交叉注意力。

随后把问题表示（任务嵌入加两个参数嵌入）放在序列首位，拼成 $(B,1+\mathrm{Budget},D)$，过 2 层 AttentionBlock，取第 0 位做分类，输出答案符号的 logits $(B,8)$。问题 token 放在首位，后面的视觉 token 通过自注意力把证据汇聚到该位置，因此最终取第 0 位读答案；这与 LLaVA 式“视觉 token 作前缀、问题作后缀”的顺序相反，但本质都是让问题与视觉证据在同一序列里交互。

## 5. 训练目标与推理流程

四个任务分别是 needle（整段只有一个事件）、first/last（首尾事件）、order（比较 A/B 谁先出现）。训练用随机 batch、batch=32、80 步、Adam lr=3e-3、交叉熵。推理时编码、压缩、过阅读器并比较答案。run.py 还打印每个预算的 KV cache 估算和每视频毫秒延迟。合成实验结果显示 keyframe 明显优于 uniform（例如预算 16 时 keyframe 0.6055、uniform 0.1992），但这只说明在“事件=高能量图案”的合成数据上关键帧更对路，不能当作真实视频结论。

## 6. 关键设计取舍与常见误区

采样压缩的代价是“没看到”：低显著但语义关键的帧会被丢掉；空间池化把细粒度文字/物体抹平；时间池化会丢失精确时间；query 压缩可学习但需要足够数据，且可能只保留与训练任务相关的信息。找单帧物体、跨长时间因果、全局摘要对预算的需求不同，应分区评测。常见误区：只看“能塞更多帧”而不算每帧 token；把时间编码加在池化后，导致顺序信息已丢；用均匀采样做长程事件任务；KV cache 公式漏掉 $K$ 与 $V$ 两份；把“检索到答案”误当成“推理正确”。要区分“没看到”和“看到但没推理出来”，需要 oracle/上限对照、逐步换 token 的诊断或人工检查注意力与证据位置。长视频评测应分层：短片段定位、跨段比较、全局摘要、计数/速度、因果。还要构造乱序、黑帧、截断与重复片段，检查模型是否真的使用时间信息；只测自然视频会让“语言先验答题”混进准确率。

## 7. 与本课机制实验的对应

core.py 中 make_qa_dataset 生成五种张量；sinusoidal_positions 返回 $(L,D)$；AttentionBlock 处理 $(B,N,D)$；FrameEncoder 输出 $(B,T,P,D)$；uniform_tokens、keyframe_tokens、spatial_pool_tokens、temporal_pool_tokens 对应四类压缩；PerceiverCompressor 用 query 压缩；VideoQAModel 把压缩方法、预算、问题参数组合起来；StreamingMemory/StreamingQAModel 做 64 帧分块（CHUNK=8，MEM_SLOTS=8）更新。可做消融：固定预算 8，比较五种压缩；固定方法，比较预算 8/16/32；把 $T=32$ 扩到 64，观察流式与均匀采样的差异。StreamingMemory 的 $S=8$ 槽位是固定摘要，不能无损回溯；CHUNK=8 决定更新频率、延迟与记忆稳定性。块太大，块内细节仍会丢；块太小，更新次数和延迟增加。

## 8. 自测与论文阅读提示

用 2 分钟回答：token 数由哪些量决定；五种压缩各丢什么；为什么不同任务预算不同；时间怎么表示；长视频评测为何要包含 needle、时序定位、因果和摘要；如何排查“没看到/没推理”。论文主读 LongVILA 的系统与长上下文训练思路，配合 LongVA、Video-MME、LongVideoBench、Qwen2.5-VL 理解真实评测。注意区分工程上的上下文扩展、视觉 token 压缩和评测设计，不要把本课的 toy 数字当论文指标。原始论文见 arXiv:2408.10188。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：LongVILA: Scaling Long-Context Visual Language Models for Long Videos
- 作者：Yukang Chen, Fuzhao Xue 等（NVIDIA 等）
- 发表：arXiv 2024（2024）
- arXiv：<https://arxiv.org/abs/2408.10188>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only long-video-understanding --papers`）

### 1. 研究背景与问题

长视频理解的核心矛盾是：要覆盖更长时间，就要抽更多帧；每帧又产生大量 patch token，导致序列长度、注意力和 KV cache 同时膨胀。现有 VLM 的上下文窗口通常只有几千 token，直接处理几分钟视频会超出预算；而简单减少帧数又会丢失关键事件。LongVILA 把问题定义为“如何把长上下文视觉语言模型扩展到 256K token 级别”，并把它拆成三个子问题：一是训练系统如何高效处理超长多模态序列；二是需要什么样的长视频数据与训练流程；三是如何评测模型是否真的利用了长上下文。论文指出，仅把 LLM 的上下文窗口拉长并不够，视觉 token 的并行切分、长视频数据的构造和评测基准都需要配套设计。作者以 VILA 为基础，提出一套从数据、训练到评测的完整方案。

### 2. 核心贡献

- 提出 Multi-Modal Sequence Parallelism（MM-SP），把多模态长序列切分到多张 GPU 上训练和推理，降低单卡显存压力，并保持注意力计算的正确性；官方报告该方案可在 256 张 GPU 上支持 2M token 上下文的训练。
- 给出长上下文 VLM 的训练流程：在原有对齐、预训练和指令微调的基础上，增加长上下文扩展和长视频监督微调两个阶段，形成五阶段 pipeline；上下文扩展到 256K。
- 构建 LongVILA-1.2M 长视频数据集，包含约 120 万条长视频-文本样本，用于长上下文训练。
- 构建 LongVILA-Caption 长视频描述评测集（100 个长视频），并结合 VideoMME、MVBench、LongVideoBench 等公开基准评测长上下文能力。
- 训练 LongVILA-8B，并在长视频基准上报告随上下文长度增加的性能提升，验证系统与数据的有效性。

### 3. 方法与结构

LongVILA 的方法可以分成“并行训练系统”和“训练流程”两部分。先看序列并行。设一条多模态序列长度为 $N$，由视觉 token 和文本 token 拼接而成。MM-SP 把序列切成 $P$ 段，分给 $P$ 张 GPU；每张卡只保存自己那一段的激活和 KV，注意力计算通过卡间通信汇总全局信息。用公式表示，第 $i$ 张卡持有 $X_i\in\mathbb{R}^{N/P\times D}$，计算注意力时需要所有卡的 $K,V$：

$$
\mathrm{Attention}(Q_i, K, V) = \mathrm{softmax}\left(\frac{Q_i K^\top}{\sqrt{d}}\right)V
$$

其中 $K,V$ 由各卡的 $K_j,V_j$ 拼接得到。实现上通常采用环形注意力或 all-gather 的方式，避免把完整序列复制到每张卡。MM-SP 的关键在于同时处理视觉 token 和文本 token：视觉 token 数量大、连续性强，文本 token 数量小但需要与视觉 token 交互；如果只对文本做序列并行，视觉 token 仍会占满单卡显存。LongVILA 把两类 token 都纳入切分，并在通信时保持位置编码与因果 mask 的正确性。训练流程采用五阶段 pipeline：对齐、预训练、短序列监督微调、上下文扩展、长视频监督微调。其中与长视频最相关的是后两个新增阶段：上下文扩展阶段把上下文窗口拉长到 256K，并用长视频数据训练，使模型学会在长序列中定位信息；长视频监督微调阶段用长视频指令数据做 SFT，提升长视频问答和描述能力。数据流上，长视频被抽帧、编码成视觉 token，与文本指令拼接后送入 LLM；训练时通过 MM-SP 切分，推理时同样可以切分以支持超长输入。论文还讨论了位置编码外推、注意力 mask 和 batch 内序列长度不均衡等工程问题。

### 4. 数据、训练与实验设置

LongVILA 的训练数据包括常规图像/视频数据和长视频数据。长视频数据 LongVILA-1.2M 约 120 万条，覆盖长视频描述、问答等任务；论文通过长视频采样和文本生成构造训练样本。训练按五阶段 pipeline 进行：上下文扩展阶段使用 256K 上下文和长视频数据，长视频监督微调阶段使用长视频指令数据。基线与对照包括：VILA 原始模型、仅扩展 LLM 上下文而不做长视频训练、不同上下文长度（如 8K 与 256K）、以及是否使用 MM-SP。评测方面，论文构建 LongVILA-Caption 长视频描述评测集（100 个长视频，按正确性、细节程度和上下文理解等维度评估），并在 VideoMME、MVBench、LongVideoBench 等公开长视频基准上评测；同时报告训练/推理吞吐和显存占用，以证明 MM-SP 的系统收益。实验设置上，LongVILA-8B 以 VILA-8B 为基础，视觉编码器与 LLM 的组合沿用 VILA；长上下文训练需要处理超长序列，因此 batch size、梯度累积和序列切分方式都会影响吞吐。论文还报告了不同上下文长度下的性能曲线，用来回答“更长的上下文是否真的被利用”这一问题。

### 5. 主要结果与证据

论文的主要证据有三类。第一，长上下文扩展有效：把上下文从 8K 扩展到 256K 后，LongVILA-8B 在 LongVILA-Caption 与公开长视频基准上的表现提升，说明模型能够利用更长的视频上下文，而不是仅仅“塞进更多 token”。第二，MM-SP 带来系统收益：在超长序列训练和推理中，MM-SP 相比朴素的数据并行或序列并行降低了单卡显存占用，并提升了吞吐；论文用不同序列长度和不同并行配置的对照来支撑这一点。第三，长视频数据与训练流程有效：仅扩展 LLM 上下文、不做长视频训练的基线在长视频任务上表现较弱，而加入 LongVILA-1.2M 和分阶段训练后性能明显改善。消融还讨论了上下文长度、训练阶段、数据规模和并行策略的影响。论文的定性例子展示了模型能够在长视频中定位特定事件、回答跨时间段的问题，并在摘要任务中覆盖更多内容。需要强调，这些结果是在论文的长视频评测设置下得到的；本仓库 `impl/` 中的合成视频实验（如 keyframe 与 uniform 的对比、KV cache 估算）只是帮助理解 token 预算和压缩机制，不能当作 LongVILA 的论文指标。

### 6. 局限与影响

LongVILA 的局限首先在成本：256K 上下文意味着巨大的注意力计算和 KV cache，即使有 MM-SP，训练和推理仍然昂贵；长视频数据的构造也需要大量算力和人工/模型标注。其次，长上下文并不等于长程理解：模型可能利用语言先验或局部帧回答问题，而不一定真正整合了整段视频；LongVILA-Caption 等长视频评测虽然试图诊断这一点，但评测任务仍有限。第三，视觉 token 的冗余问题没有从根本上解决：LongVILA 主要靠扩展上下文来容纳更多帧，而不是在 token 层面做高效压缩；后续工作需要在“看得更多”和“看得更精”之间做权衡。第四，论文的系统实现依赖特定的并行框架和硬件配置，迁移到其他训练栈需要工程适配。影响方面，LongVILA 把长上下文 VLM 从“模型窗口”推进到“系统、数据、评测”三位一体，后续的长视频模型（如 LongVA、Qwen2.5-VL 等）在长上下文训练、视觉 token 压缩和长视频评测上都受到这类工作的启发。它也提醒研究者：长视频评测必须区分“信息是否在上下文中”和“模型是否推理正确”，否则很容易高估模型能力。

### 7. 阅读路线与思考题

建议先读引言，明确 LongVILA 要解决的是“系统 + 数据 + 评测”而非单一模型结构；再读 MM-SP 部分，画出序列切分、KV 通信和注意力计算的流程；然后读训练流程与 LongVILA-1.2M 的构造，最后看 LongVILA-Caption 与公开长视频基准的设计和上下文长度曲线。阅读时把 LongVILA 与 LongVA、Video-MME、LongVideoBench 对照：前者侧重训练系统与长上下文扩展，后者侧重评测设计。思考题：为什么仅扩展 LLM 上下文不够？MM-SP 与普通序列并行的区别是什么？视觉 token 和文本 token 在切分时各有什么难点？长视频数据如何保证覆盖长程事件？LongVILA-Caption 等长视频评测如何避免“语言先验答题”？上下文从 8K 扩展到 256K 后，性能提升来自“看到更多帧”还是“更好的训练”？把这些问题与课程 `impl/` 中的 token 预算、KV cache 估算、uniform/keyframe 采样和流式记忆对应起来，注意区分系统层面的上下文扩展与算法层面的 token 压缩。扩展阅读见课程 README 的“扩展论文”和“官方资源”。

## 扩展论文

- [Video-LLaVA: Learning United Visual Representation by Alignment Before Projection (2311.10122)](https://arxiv.org/abs/2311.10122)
- [LongVA: Long Context Transfer from Language to Vision (2406.16852)](https://arxiv.org/abs/2406.16852)
- [Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis (2405.21075)](https://arxiv.org/abs/2405.21075)
- [LongVideoBench: A Benchmark for Long-context Interleaved Video-Language Understanding (2406.16858)](https://arxiv.org/abs/2406.16858)
- [LongVILA: Scaling Long-Context Visual Language Models for Long Videos (2408.10188)](https://arxiv.org/abs/2408.10188)
- [Qwen2.5-VL Technical Report (2502.13923)](https://arxiv.org/abs/2502.13923)

## 官方资源

- [LongVILA 官方仓库](https://github.com/NVlabs/LongVILA)
- [LongVA 官方仓库](https://github.com/EvolvingLMMs-Lab/LongVA)

## 学习仓库与补充资料

- [Video-LLaVA（第 33 课）](../33-video-llava/README.md)
- [Qwen2.5-VL 官方仓库](https://github.com/QwenLM/Qwen2.5-VL)
- [Video-MME](https://github.com/MME-Benchmarks/Video-MME)

## 读完要能回答

1. 长视频的视觉 token 数由哪些变量决定？如何估算显存和上下文长度？
2. 帧采样、token pooling、query-based compression 分别丢失什么信息？
3. 为什么“找一帧里的物体”和“跨长时间比较/因果”需要不同的 token 预算？
4. 时间位置编码/绝对时间 token 如何表示长视频中的时间？
5. 长上下文评测为什么要包含 needle-in-video、时序定位、因果推理和全局摘要？
6. 长视频 token 压缩后，怎样判断是“没看到”还是“看到了但没推理出来”？

## 机制实验（本地可跑）

实现视频 token 压缩器：均匀采样 vs 关键帧、空间 pooling、时间池化、query/Perceiver 压缩；做一个合成的长视频 QA 数据集（隐藏目标/时间顺序/首尾事件），比较不同 token 预算下的准确率、显存和延迟。实现 streaming memory 的简单摘要更新。

## 真实任务（作品集）

用 Qwen2.5-VL-7B 或 LongVILA 在 Video-MME/LongVideoBench 中抽 50 条，比较 8/32/128 帧、token 压缩开关和不同 max context；报告准确率、视觉 token 数、p95 延迟和失败类型。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：33 · Video-LLaVA](../33-video-llava/README.md) · [下一站：35 · 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用 →](../../04-retrieval-doc/35-multimodal-retrieval/README.md)
