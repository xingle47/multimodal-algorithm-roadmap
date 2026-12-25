# 40 · 长视频理解：视觉 token 压缩、时间定位与长上下文 知识点与原理讲解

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
