# 06 · 分布式训练与大规模系统 知识点与原理讲解

## 1. 这课解决什么问题

训练大模型首先撞上的往往是显存墙，而不是算力墙。以混合精度 Adam 为例，每个参数不仅占一份权重，还要保存梯度、fp32 master 权重以及一阶、二阶动量；论文把这几类合称模型状态（model states）。按论文口径，参数 $\Psi$ 的模型仅模型状态就需要 $16\Psi$ 字节：$2\Psi$ 的 fp16 参数、$2\Psi$ 的 fp16 梯度，以及 $12\Psi$ 的 fp32 优化器状态。一个 1.5B 参数的 GPT-2，权重用 fp16 只占约 3GB，但训练时模型状态已约 24GB；再叠加激活、临时缓冲和碎片，32GB 的卡就放不下。标准数据并行（DP）把模型状态完整复制到每张卡，增加卡只能加吞吐，不能让单卡显存下降。

本课要回答三个问题：为什么 DP 的显存会随参数规模线性增长；All-Reduce、Reduce-Scatter、All-Gather 在数据流里各自做什么；ZeRO 如何用三级分片把每卡模型状态从 $16\Psi$ 降到 $4\Psi+12\Psi/N_d$、$2\Psi+14\Psi/N_d$ 乃至 $16\Psi/N_d$，以及每级要付多少通信代价。学完后你应该能推导显存公式、估算通信量、读懂 DeepSpeed ZeRO 和 PyTorch FSDP 的配置，并判断在给定模型和卡数下该选哪一级。

## 2. 前置知识

需要先掌握 Transformer 的基本结构和训练流程（课程 `transformer`）：知道参数、梯度、优化器、反向传播和混合精度训练。需要理解课程 `llm-training-optimizers` 中 Adam 的状态：一阶动量 $m$、二阶动量 $v$ 与 fp32 master 权重各自是每个参数一份；正是这些状态造成了 12 字节/参数的优化器显存。还要知道数据并行的基本做法：每个 rank 拿一份不同的数据，前向反向得到本地梯度，再对梯度求平均。集合通信（collective）的名字会在本课定义，不要求事先熟悉 NCCL；只要会读矩阵大小、能按字节数做数量级估算即可。文中的 $\Psi$ 表示参数量，$N_d$ 表示数据并行度（DP degree），$K$ 表示优化器状态相对参数的字节倍数；混合精度 Adam 取 $K=12$。

## 3. 核心概念与公式

**模型状态为什么是 $16\Psi$。** 混合精度训练用 fp16 做前向/反向，以利用 Tensor Core 并减少激活显存，但更新时需要 fp32 精度。论文的拆账是：fp16 参数 $2\Psi$，fp16 梯度 $2\Psi$，优化器状态中 fp32 master 权重、一阶矩、二阶矩各 $4\Psi$，合计

$$
M_{\text{model}}=(2+2+K)\Psi=16\Psi\quad(\text{Adam}, K=12).
$$

这还没有算激活。论文用 1.5B 参数、序列长度 1024、batch 32 的 GPT-2 举例：其模型状态约 24GB，而激活约 60GB；用 activation checkpointing 可以降低激活，但要付出重算开销。显存问题因此是“模型状态 + 激活 + 临时缓冲 + 碎片”的总和，ZeRO-DP 主要处理前者，ZeRO-R 处理后者。

**数据并行与梯度平均。** 标准 DP 中，每个 rank 复制完整模型，处理一个 micro-batch，得到本地梯度 $g_r$，然后做一次 all-reduce 求平均：

$$
g=\frac{1}{N_d}\sum_{r=1}^{N_d} g_r,\qquad
\theta\leftarrow \theta-\eta\,\mathrm{Adam}(g;m,v).
$$

所有 rank 用同一份平均梯度更新自己的完整副本。计算和通信的粒度都很大，所以 DP 的效率高；但每个 rank 的显存是 $16\Psi$ 加上激活，和 $N_d$ 无关。

**三个集合原语。** All-Reduce 让每个 rank 都得到所有 rank 求和的完整结果，环形实现等于 Reduce-Scatter 加 All-Gather。Reduce-Scatter 把总结果按 rank 切成互不重叠的分片，每个 rank 只拿到自己那一片；All-Gather 把各个 rank 持有的分片拼回完整张量。对长度为 $\Psi$ 的缓冲区，每个原语在每个 rank 上的通信量约为 $\frac{N_d-1}{N_d}\Psi$ 个元素，因此 all-reduce 约为 $2\Psi$，当 $N_d$ 较大时接近这个上限。通信量按元素数计；混合精度下梯度与参数用 fp16，还要乘以 2 字节。

**ZeRO-DP 的三级分片。** 记 $N_d$ 为 DP degree。Stage 1（$P_{os}$）只把优化器状态切成 $N_d$ 份，参数和梯度仍完整复制，因此每卡

$$
M_{\text{Stage1}}=2\Psi+2\Psi+\frac{K\Psi}{N_d}=4\Psi+\frac{12\Psi}{N_d}.
$$

Stage 2（$P_{os+g}$）再加上梯度分片。反向时不再 all-reduce 完整梯度，而是 reduce-scatter 出各自负责的梯度分片，所以

$$
M_{\text{Stage2}}=2\Psi+\frac{(2+K)\Psi}{N_d}=2\Psi+\frac{14\Psi}{N_d}.
$$

Stage 3（$P_{os+g+p}$）把参数本身也分片，前向和反向需要时再按需 all-gather：

$$
M_{\text{Stage3}}=\frac{(2+2+K)\Psi}{N_d}=\frac{16\Psi}{N_d}.
$$

在 $N_d$ 较大时，三级的每卡模型状态相对 DP 分别接近 $4\times$、$8\times$、$N_d\times$ 的下降；有限 $N_d$ 时前两个倍数会略小。

**通信量。** 论文的结论是：Stage 1 与 Stage 2 的通信量仍为每步 $2\Psi$，与标准 DP 相同；Stage 3 为 $3\Psi$，即 $1.5\times$。原因是标准 DP 的 all-reduce 本身就可以看成 reduce-scatter（$\Psi$）加 all-gather（$\Psi$）。Stage 1/2 把 all-reduce 的前半换成 reduce-scatter 以得到梯度分片，再把长度为 $\Psi$ 的 all-gather 用于同步更新后的参数，总量仍是 $2\Psi$；Stage 3 在前向和反向各 all-gather 一次参数（共 $2\Psi$），再做一次梯度 reduce-scatter（$\Psi$），所以是 $3\Psi$。注意这是算法通信量，真实时间还取决于通信原语、拓扑、带宽和延迟。

**系统总显存与规模。** 对 $N_d$ 张卡，DP 的模型状态总量是 $16\Psi N_d$，Stage 3 只有 $16\Psi$，这就是“把整个集群的显存合并起来”的含义。论文给出 7.5B 参数、64 卡时，四个方案的模型状态分别为 120GB、31.4GB、16.6GB、1.9GB（四舍五入），这正是把上式代入 $\Psi=7.5\times10^9$、$N_d=64$ 的结果。若把 1T 模型放 1024 卡，Stage 3 每卡约 15.6GB，落在 32GB 卡的范围内。这些表只算模型状态；激活和临时缓冲还要另算。

## 4. 模型结构 / 算法流程与数据流

ZeRO 不改网络结构，改的是训练系统里“谁存什么、什么时候通信”。计算图仍是一次前向加一次反向；变的是参数、梯度、优化器状态在各 rank 间的分布。

**扁平参数与分片。** 实现时通常把全部参数展平成一个长度为 $\Psi$ 的连续向量，顺序固定，再切成 $N_d$ 个连续分片，rank $r$ 持有第 $r$ 片。优化器状态（master、$m$、$v$）也按同样的切分存放；Stage 2 的梯度只保留自己负责的分片，Stage 3 连参数也只保留分片。切分要尽量均匀，分片长度是 $\lceil\Psi/N_d\rceil$ 附近；实际 DeepSpeed/FSDP 会把参数按层或按 FlatParameter 分组，便于在需要时只通信一层，而不必一次 gather 整个模型。

**一步训练的典型数据流。** 以 Stage 3 为例：

1. 每个 rank 拿自己的 micro-batch；前向开始前，从其他 rank all-gather 本层所需的参数分片，拼成完整参数。前向结束后可以释放这些临时参数。
2. 反向传播需要参数时再 all-gather 一次；各 rank 得到本地梯度。
3. 梯度在拥有对应参数分片的 rank 上 reduce-scatter（或按 bucket 归约），每个 rank 只保留自己的梯度分片。
4. 每个 rank 只用自己的分片和对应的梯度分片更新优化器状态与参数分片。
5. 进入下一步；参数分片在下一次前向时再按层 all-gather。Stage 1/2 则把“按需 gather”换成“更新后立即 all-gather 并保持完整参数”，每卡多存参数，但少做后续 gather。

**分步对比。** 把参数、梯度、优化器状态都记为每卡完整量，可以写成：

| 方案 | 每卡参数 | 每卡梯度 | 每卡优化器状态 | 每步通信 |
|---|---|---|---|---|
| DP | $2\Psi$ | $2\Psi$ | $12\Psi$ | $2\Psi$ |
| ZeRO-1 | $2\Psi$ | $2\Psi$ | $12\Psi/N_d$ | $2\Psi$ |
| ZeRO-2 | $2\Psi$ | $2\Psi/N_d$ | $12\Psi/N_d$ | $2\Psi$ |
| ZeRO-3 | $2\Psi/N_d$ | $2\Psi/N_d$ | $12\Psi/N_d$ | $3\Psi$ |

通信列的单位是“每步 fp16 元素数”，实际字节还要乘 2。这里的通信量是在环式集合原语下的算法量，实际实现有 bucket、流水线和重叠，峰值不一定等于这个数，但量级一致。

**与 DeepSpeed、FSDP 的对应。** DeepSpeed 的 `stage` 1/2/3 就对应 $P_{os}$、$P_{os+g}$、$P_{os+g+p}$；PyTorch FSDP 的 `FULL_SHARD` 对应 Stage 3，`SHARD_GRAD_OP` 对应 Stage 2，`NO_SHARD` 对应普通 DP，`HYBRID_SHARD` 用于节点内/节点间不同策略。FSDP 以 FlatParameter 为分片单位：前向 all-gather、反向 all-gather 与 reduce-scatter，与上面 Stage 3 的流程一致。ZeRO-R 的 Pa（把激活检查点也按 MP 维度分片）、CB（常数大小 all-gather 缓冲）、MD（预分配连续缓冲做去碎片）解决的是激活、临时缓冲和碎片；它们和 ZeRO-DP 是互补的，不是二选一。

**张量形状。** 对一个 batch 为 $B$、序列长为 $T$、隐藏维为 $H$、层数为 $L$ 的 Transformer，激活量级约为 $B\times T\times H\times L$ 乘一个实现相关系数；论文脚注还指出激活与层数、隐藏维、序列长、batch 成正比。模型状态分片后的每份形状是 $(\Psi/N_d)$；前向时临时拼接到 $(\Psi)$。本课实验用小型 MLP，参数形状与此无关，但扁平化、分片、gather/scatter 的数据流是一样的。

## 5. 训练目标与推理流程

ZeRO 不改变训练目标，也不改变每步的数学更新。设全局 batch 是各 rank micro-batch 的并集，标准的数据并行目标是

$$
L(\theta)=\frac{1}{N_d}\sum_{r=1}^{N_d}\frac{1}{|B_r|}\sum_{(x,y)\in B_r}\ell(f_\theta(x),y).
$$

对 $\theta$ 求导后就是各 rank 梯度的平均。只要 Stage 1/2/3 的分片、gather 与 reduce-scatter 逻辑正确，它们和 DP 的更新在精确算术下完全等价；这也是本课实验要验证的点。实际工程中会有浮点归约顺序、低精度舍入、非确定性算子的差异，通常只是很小的数值差，不应被误认为算法变化。

混合精度训练的流程是：用 fp16 参数做前向，反向得到 fp16 梯度，在 fp32 master 上做 Adam 更新，再把结果写回 fp16 参数。为避免梯度过小在 fp16 中下溢，通常还要 loss scaling。ZeRO 的分片可以叠加在这些做法上。论文的显存公式默认每个参数有 fp16 参数、fp16 梯度、fp32 master 与 fp32 优化器状态；本课实验为了在 CPU 上比较等价性，计算张量保持 fp32，显存则按论文口径解析计算。

数据并行还有一个常被忽略的旋钮：global batch 等于 micro-batch 乘 $N_d$（再乘梯度累积步数）。ZeRO 省下的显存常被用来放大 micro-batch，从而提高算术强度、提升 GPU 利用率；论文报告 60B 模型从 64 卡扩到 400 卡时的超线性加速，部分原因正是每卡能放更大的 batch。但 batch 不能无限增大：超过 critical batch size 后会损害收敛。工程上需要用 loss 曲线、学习率调度和梯度累积来平衡显存、吞吐与收敛。

训练结束后，推理不需要梯度和优化器状态，模型权重只占 $2\Psi$ 字节（fp16），再加上 KV cache 等推理状态；因此 ZeRO 主要是一个训练阶段的记忆优化。用 ZeRO-3/FSDP 训练出的 sharded checkpoint 在推理前通常要合并成完整权重，或者使用专门的分片推理方案；训练时每层 all-gather 的调度不等于一个高效的推理服务方案。本课实验只覆盖训练更新，不做生成或推理。

## 6. 关键设计取舍与常见误区

第一，Stage 3 不是“无脑最优”。它省显存最多，但通信量从 $2\Psi$ 增至 $3\Psi$，还要在前向和反向多次 all-gather 参数，延迟与调度开销更高。如果 Stage 1/2 已经能装下模型，通常优先选较小的 stage；跨节点带宽紧张时，Stage 3 的代价更明显。

第二，ZeRO-DP 只减少模型状态，激活仍然在每张卡上复制。如果 batch、序列长度或层数使激活成为主要占用，只调到 Stage 3 仍可能 OOM；需要 activation checkpointing、ZeRO-R 的激活分片，甚至 offload。把它们说成“开了 ZeRO 就一定放得下”是常见误解。

第三，per-GPU 总显存不会像模型状态那样线性下降：总显存等于模型状态加激活再加临时缓冲。系统总显存也类似：DP 的模型状态总量是 $16\Psi N_d$，Stage 3 是 $16\Psi$，但激活总量仍随卡数增长。比较方案时要同时看每卡和全系统两个视角。

第四，不要混淆 All-Reduce 与 Reduce-Scatter。All-Reduce 后每个 rank 有完整结果；Reduce-Scatter 后每个 rank 只有 $1/N_d$ 的归约结果。把 reduce-scatter 当作“已经得到完整梯度”会在实现 ZeRO 时出错；反过来，Stage 3 在更新后也不必立刻 all-gather 完整参数，等下一次前向按需 gather 即可。

第五，$16\Psi$ 中的 $12\Psi$ 不只是 Adam 的 $m$ 和 $v$，还包括 fp32 master 权重；只算 $m,v$ 会低估显存。若换用 SGD、AdaGrad 或 8-bit optimizer，$K$ 会变，公式要重推，但“分片、按需 gather”的思想不变。

第六，ZeRO 不是模型并行。它保持 DP 的完整计算粒度，不把矩阵乘拆到不同 card，因此模型代码基本不用改；但也因此不能替代张量并行或流水线并行。实际训练常把 ZeRO 与 MP/PP 组合：论文指出组合后每卡显存最多可再降 $N_m$ 倍。

第七，通信量“不变”不等于“没有代价”。Stage 1/2 的总量虽然和 DP 相同，但通信发生的时机、消息大小、bucket 设计、与反向计算的重叠都会影响实际吞吐；论文中的通信分析是算法层面的，不替代基准测试。

第八，别把论文的“trillion”当成已完成的训练。论文的评估实现 ZeRO-100B 是 Stage 2 加 ZeRO-R，最大实测模型是 170B（结合 MP）和 13B（纯 DP），100B 级模型在 400 卡上达到 15 Petaflops；1T 是在 1024 卡上的显存分析，按当时算力训练时间并不现实。读论文要分清“实测”“分析”和“展望”。

最后，工程细节会决定实际收益：通信与计算重叠、通信桶大小、连续内存、梯度裁剪、loss scaling、checkpoint、失败恢复、节点拓扑和 NCCL 配置都会影响结果。论文还提到内存碎片曾导致“明明还有超过 30% 空闲却 OOM”，这就是 CB 和 MD 存在的理由。

## 7. 与本课机制实验的对应

`impl/` 在单进程 CPU 上模拟 $N_d=4$ 个 rank，工作负载是 `TinyMLP`（输入 128、隐藏 512、输出 4 类，$\Psi=330{,}756$），每个 rank 一个 micro-batch 为 16，global batch 为 64，训练 60 步，Adam 学习率 $10^{-3}$，模型种子 1337、数据种子 2024。`core.py` 把全部参数展平成一条一维向量，用 `reduce_scatter_mean`、`all_gather_params` 模拟三个集合原语；DP 做全量梯度平均，ZeRO-1/2 只更新各自的分片，ZeRO-3 在每步前向前 all-gather 参数，并按论文把反向的那次参数 all-gather 也计入通信量。`per_gpu_state_bytes` 按 $K=12$、fp16 参数/梯度的口径实现上面的显存公式；激活由一次 `saved_tensors_hooks` 前向估计，约为每卡 0.598MB，四个方案相同并额外计入。

实际运行结果：四种方案的训练 loss 都从 1.3849 降到 0.4410（最低约 0.3025），逐 step 比较的 loss 最大差和最终参数最大绝对差都是 0；也就是说，这个玩具实现里 ZeRO 只是“换了状态放在哪里”，更新和 DP 完全一致。显存方面，DP、ZeRO-1/2/3 的每卡模型状态分别是 5.292、2.315、1.819、1.323MB，加上 0.598MB 激活后是 5.890、2.914、2.417、1.921MB；系统模型状态合计从 21.168MB 降到 5.292MB。通信量每步分别是 1.3230、1.3230、1.3230、1.9845MB，Stage 3 正好是 DP 的 1.5 倍；60 步累计 79.38、79.38、79.38、119.07MB。把公式代入论文算例，7.5B、64 卡的四个方案给出 120.0、31.4、16.6、1.9GB（仅模型状态），与论文 Table 1 的四舍五入一致。

实验的边界要说清楚：这是机制实验，不是论文复现。所有 rank 共用一张 CPU，用 Python 张量模拟通信，没有真正测 NCCL 带宽或延迟；模型状态是按论文口径算出来的，不是本机显存峰值；没有实现混合精度舍入、loss scaling、activation checkpointing、offload、bucket/overlap，也没有模型并行。因此它适合验证公式、数据流和数值等价性，不能用来宣称复现了 100B/400 卡的结果。完整接口、形状和自测问题见 `impl/README.md`，原始输出见 `impl/results.md`。

## 8. 自测与论文阅读提示

合上讲义，先回答这几个问题：1）混合精度 Adam 下为什么是 $16\Psi$，$K=12$ 由哪些张量组成？2）All-Reduce 与 Reduce-Scatter + All-Gather 是什么关系，为什么环形 all-reduce 的通信量接近 $2\Psi$？3）写出 ZeRO 三级的每卡显存公式，并说明为什么 Stage 1/2 的通信量仍是 $2\Psi$、Stage 3 是 $3\Psi$。4）为什么激活内存不会因 ZeRO-DP 自动消失？ZeRO-R 的 Pa、CB、MD 分别处理什么？5）如果模型有 13B 参数、8 张 80GB 卡（模型状态按论文口径，先忽略激活），各 stage 能不能装下？6）ZeRO 和 FSDP 的配置如何一一对应？7）为什么论文的 1T 结果是分析预测，而不是本论文实际训练了 1T 模型？8）训练结束后做推理，为什么优化器状态和梯度不再相关，权重通常只需 $2\Psi$ 字节？

阅读论文时，建议按“问题—洞察—机制—分析—证据”的顺序：先读摘要和第 1 节理解内存墙与相关工作的局限；再读第 3 节把 $16\Psi$ 拆出来；接着读第 5 节的三个分片阶段和 Table 1，亲手把数字代进去；然后读第 6 节 ZeRO-R 和第 7 节的通信分析；最后看后面的实现与评估章节，理解超线性扩展的实验证据。对照 [DeepSpeed 的 ZeRO 文档](https://www.deepspeed.ai/tutorials/zero/) 和 PyTorch FSDP 教程，看工业实现如何处理 bucket、overlap 和多级并行。论文的延伸工作 ZeRO-Offload、ZeRO-Infinity 把优化器状态/参数卸载到 CPU/NVMe，适合在理解本课后再读。读的时候要特别留意假设：$N_d$ 个分片均匀、显存公式只算模型状态、Stage 3 在本论文的评估实现之外、1T 是容量分析；这些边界决定结论能推到多远。
