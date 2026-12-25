# ZeRO-DP 最小机制实现：把模型状态切成 N 份

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 这不是对论文 100B/400 卡结果的复现，而是在单进程 CPU 上验证 ZeRO 的显存公式、数据流和数值等价性。

## 1. 一句话理解

数据并行时，每张卡本来都要完整保存参数、梯度和优化器状态；ZeRO 把这些模型状态切成 N 份，让每张卡只存一份，需要时再用 all-gather 拼回、用 reduce-scatter 归约出去。这样增加卡既能增加算力，也能增加总显存。

## 2. 论文方法是什么

ZeRO（Zero Redundancy Optimizer）是 ZeRO 论文的核心方法。它把混合精度 Adam 训练的模型状态拆成 $2\Psi$ 的 fp16 参数、$2\Psi$ 的 fp16 梯度和 $K\Psi$ 的 fp32 优化器状态；Adam 混合精度下 $K=12$，合计 $16\Psi$ 字节。然后按分片对象分三级：

- **Stage 1，$P_{os}$**：只分片优化器状态，每卡模型状态为 $4\Psi+12\Psi/N_d$；
- **Stage 2，$P_{os+g}$**：再分片梯度，每卡模型状态为 $2\Psi+14\Psi/N_d$；
- **Stage 3，$P_{os+g+p}$**：再分片参数，每卡模型状态为 $16\Psi/N_d$。

$N_d$ 是数据并行度，等于参与的数据并行 rank 数。论文还说，Stage 1 和 Stage 2 的每步通信量仍是 $2\Psi$，Stage 3 是 $3\Psi$；这里的 $\Psi$ 按元素数计，换算字节时 fp16 还要乘 2。除 ZeRO-DP 外，论文用 ZeRO-R 处理激活、临时缓冲和内存碎片（$P_a$、$C_b$、$M_d$）。

## 3. 为什么这样设计

标准 DP 里，每个 rank 处理不同的数据，算出本地梯度后做 all-reduce，再各自更新一份完整模型。这个做法的计算粒度大、通信效率高，但每卡显存不随卡数下降；模型一大，优化器状态就先把 GPU 撑爆。模型并行虽然分片参数，却把计算也切碎了，需要大量层间通信，跨节点时效率容易下降。

ZeRO 的出发点是：**模型状态是冗余的，但计算不必冗余**。所有 rank 仍完整执行前向和反向，保持 DP 的计算粒度；冗余只在于“每个人都存了一份相同的参数/梯度/优化器状态”。所以 ZeRO 用“分片 + 按需通信”消除冗余，而不是改变模型结构或优化算法。这也是它能和普通 DP 保持相同训练数学、又能把显存降到接近 $1/N_d$ 的原因。

实现上有三个关键点：

1. **扁平参数**：把所有参数拼成一个连续向量再切分，切分边界和参数顺序固定，便于 all-gather / reduce-scatter 按分片处理。
2. **优化器状态与参数分片对齐**：rank $r$ 的优化器状态分片对应 rank $r$ 的参数分片，更新时只需要对应的梯度分片。
3. **通信与计算重叠**：真实系统并不是等全部梯度算完再通信，而是按 bucket 归约、按层预取，让 all-gather / reduce-scatter 和前后向计算重叠；本实验为了看清机制，把这些步骤按顺序模拟。

## 4. 数据流与张量形状

本实验的模型是一个三层的 `TinyMLP`：输入 128 维，隐藏层 512 维，输出 4 类。设 batch 为 $B$：

```text
x                       (B, 128)
  │ fc1 + GELU
  ▼
h1                      (B, 512)
  │ fc2 + GELU
  ▼
h2                      (B, 512)
  │ fc3
  ▼
logits                  (B, 4)
  │ cross_entropy
  ▼
loss                    标量

flatten(params)         (330756,)
  │ tensor_split(4)
  ▼
4 个分片，每个          (82689,)
```

具体到本实验：$B=16$ 是每个 rank 的 micro-batch，4 个 rank 合计 global batch 64；模型参数总量 $\Psi=330{,}756$，$330{,}756/4=82{,}689$，能整除。训练一步的流程是：

1. 每个 rank 取自己的 `(16, 128)` 输入，前向得到 `(16, 4)` logits，算交叉熵损失。
2. 每个 rank 反向，得到长度为 $\Psi$ 的梯度向量；DP 对 4 份梯度做 all-reduce 平均。
3. ZeRO-1/2 用 `torch.tensor_split` 把每份梯度切成 4 片；`reduce_scatter_mean` 对同一位置的分片求平均，每个 rank 只保留自己负责的 82,689 维梯度。
4. 每个 rank 用自己的 master / 一阶矩 / 二阶矩分片做 Adam 更新；Stage 1/2 随后 `all_gather_params` 拼回完整参数，Stage 3 只保存参数分片，下一步前向前再 gather。
5. 重复 60 步。DP、ZeRO-1、ZeRO-2、ZeRO-3 使用同一批数据、同一个初始模型和同一套 Adam 公式，因此最终参数应完全一致。

显存的账是另外算的：训练张量本身在本实现里是 fp32，但 `per_gpu_state_bytes` 按论文的混合精度口径计算每卡 fp16 参数、fp16 梯度、fp32 master 与优化器状态。这个数字不是本机 `torch.cuda.max_memory_allocated()` 的读数；它验证的是公式和分片逻辑。激活另外通过 `torch.autograd.graph.saved_tensors_hooks` 统计被反向图保存的元素数，再按 fp16 估算字节数；四个方案的激活相同，所以它不会改变它们之间的相对关系。

## 5. 核心函数

### 5.1 `TinyMLP`

- **是什么**：很小的三层 MLP，`128 → 512 → 512 → 4`，没有 Dropout。
- **为什么**：本实验关心的是分布式系统的分片和通信，不是语言建模本身；一个小模型能更快跑完，并且参数总量能被 4 整除，便于观察均匀分片。
- **怎么做**：三层 `nn.Linear`，前两层后接 GELU；输出 4 类 logits，配合合成的四分类数据。

### 5.2 `build_rank_batches(steps, world_size, micro_batch, input_dim, seed)`

- **是什么**：预先生成每个 step、每个 rank 的 `(x, y)`，返回 `[step][rank]` 的两级列表。
- **为什么**：所有方案必须看到完全相同的数据，才能验证“分片不改变训练数学”。
- **怎么做**：每步采一个全局 batch，再按 rank 切成连续的 micro-batch；标签由 `x[:,0]` 和 `x[:,1]` 的符号生成，因此任务可学但又不依赖外部数据。

### 5.3 `per_gpu_state_bytes(num_params, world_size, scheme)`

- **是什么**：返回参数、梯度、优化器状态三项的每卡字节数，以及对应的总模型状态。
- **为什么**：这是论文 Table 1 和本课全部显存结论的核心公式。
- **怎么做**：按方案从 `{"params": 2Ψ, "grads": 2Ψ, "optimizer": 12Ψ}` 出发，按 stage 把头两类和优化器状态分别除以 $N_d$。

### 5.4 `comm_bytes_per_step(num_params, scheme)`

- **是什么**：按论文口径计算每步集合通信的字节数。
- **为什么**：把“显存换通信”的代价量化。
- **怎么做**：DP 与 ZeRO-1/2 的倍数是 2，ZeRO-3 是 3；乘 $\Psi$ 和 fp16 的 2 字节。

### 5.5 `reduce_scatter_mean(grads, world_size)` 和 `all_gather_params(shards)`

- **是什么**：单进程里的 reduce-scatter 与 all-gather 模拟。
- **为什么**：在 Python 层直接体会“每个 rank 只拿自己那片”与“拼回完整参数”的区别。
- **怎么做**：前者把每份梯度 `tensor_split` 成 $N_d$ 片，对同一位置求平均；后者把 N 个分片按顺序 `torch.cat` 成完整参数。

### 5.6 `measure_activation_bytes(model, x, y)`

- **是什么**：用自动求导的 saved-tensor 钩子统计一次前向为反向保存的元素数，再按 fp16 折算字节。
- **为什么**：让“残差状态”不只是一句口号，而能给出一个可比的量级。
- **怎么做**：在 `saved_tensors_hooks(pack, unpack)` 中累计 `tensor.numel()`，走一遍前向与反向后返回；这是估计值（会受视图、别名和实现影响），不是 allocator 的峰值。

### 5.7 `adam_update(...)`

- **是什么**：手写的 fp32 Adam 更新。
- **为什么**：四种方案必须使用完全相同的更新公式，才能验证数值等价性。
- **怎么做**：$m$、$v$ 的标准偏差修正，再更新 master；本实验不使用 weight decay、不加入 loss scaling。

### 5.8 `run_scheme(scheme, initial_model, batches, world_size, lr)`

- **是什么**：在单进程里完整模拟一种方案。
- **为什么**：把“分片—归约—更新—同步”串成一个可复跑的训练循环。
- **怎么做**：每个 rank 深拷贝一份模型；DP 保存完整 master/m/v，分片方案保存各自分片；每步前向反向、归约梯度、按方案更新、按需要 all-gather 参数；最后返回 loss 曲线、最终完整参数和通信量。

## 6. 实验配置与真实结果

- 设备：CPU（单进程刻意模拟多 rank，不依赖 GPU 或多机）。
- 随机种子：模型 `torch.manual_seed(1337)`，合成数据种子 2024。
- 配置：`TinyMLP(input=128, hidden=512, classes=4)`，$\Psi=330{,}756$，`world_size=4`，`micro_batch=16`，`global_batch=64`，`steps=60`，Adam `lr=1e-3`。
- 数据：本实验不使用外部文本，输入与标签由 `torch.randn` 和符号组合即时生成。
- 训练结果：四种方案的 loss 都从 1.3849 降到 0.4410（过程中最低约 0.3025），逐 step 的 loss 最大差和最终参数最大绝对差都是 0。
- 显存（模型状态 + 激活估计，单位 MB）：

| 方案 | 参数/卡 | 梯度/卡 | 优化器/卡 | 模型状态/卡 | 激活/卡（估计） | 合计/卡 | 模型状态/系统 | 合计/系统 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DP | 0.662 | 0.662 | 3.969 | 5.292 | 0.598 | 5.890 | 21.168 | 23.562 |
| ZeRO-1 | 0.662 | 0.662 | 0.992 | 2.315 | 0.598 | 2.914 | 9.261 | 11.654 |
| ZeRO-2 | 0.662 | 0.165 | 0.992 | 1.819 | 0.598 | 2.417 | 7.277 | 9.670 |
| ZeRO-3 | 0.165 | 0.165 | 0.992 | 1.323 | 0.598 | 1.921 | 5.292 | 7.685 |

- 通信（按 fp16 元素、每步 / 60 步合计）：DP、ZeRO-1、ZeRO-2 每步 1.3230MB / 合计 79.38MB；ZeRO-3 每步 1.9845MB / 合计 119.07MB，是 DP 的 1.5 倍。
- 论文算例外推（仅模型状态，GB）：7.5B、64 卡为 120.0 / 31.4 / 16.6 / 1.9；128B、64 卡为 2048.0 / 536.0 / 284.0 / 32.0；1T、1024 卡为 16000.0 / 4011.7 / 2013.7 / 15.6（顺序为 DP、ZeRO-1、ZeRO-2、ZeRO-3）。

完整 stdout 见 [results.md](results.md)。

## 7. 与原论文/完整实现的差异

| 项目 | 原论文 / DeepSpeed | 本实现 |
|---|---|---|
| 模型规模 | 7.5B 到 100B 级，结合 MP 到 170B | 330,756 个参数的 MLP |
| 运行环境 | 64–400 块 V100，多机多卡 | 单进程 CPU，4 个模拟 rank |
| 分片对象 | 真实参数/梯度/优化器状态张量 | 扁平向量与分片，逻辑模拟 |
| 通信 | NCCL all-reduce / reduce-scatter / all-gather | Python 张量归约，按公式计字节数 |
| 精度 | fp16 参数/梯度 + fp32 master/优化器状态 | 计算用 fp32；显存按论文混合精度口径解析计算 |
| 激活 | activation checkpointing、ZeRO-R 的 $P_a$ | 用 saved-tensor 钩子估计；未做 checkpointing |
| 通信调度 | bucket、prefetch、计算/通信重叠 | 顺序执行，不建模重叠和延迟 |
| 参数分片（Stage 3） | 论文中分析并计划实现，评估系统是 Stage 2 + ZeRO-R | 实现了 Stage 3 的等价性模拟和 3Ψ 通信量计数 |
| Offload / 模型并行 | 后续 ZeRO-Offload/Infinity；可与 MP/PP 组合 | 未实现 |
| 显存测量 | 实际 GPU 显存与吞吐 | 公式计算，不是实际 allocator 峰值 |

最大的区别是：本实现**没有真的节省 CPU 内存**。为了在每个 rank 上执行前向反向，它仍然为 4 个 rank 各保留一份完整模型；Stage 3 的“分片”体现在参数/梯度/优化器状态的逻辑归属和 all-gather 流程上，而不是进程实际只分配 $1/N_d$ 的存储。因此本实验适合检查公式、数据流和数值等价性；要观察真实显存峰值、通信时间和吞吐，需要用 GPU 加 NCCL 的真实实现（见 [SOURCES.md](../code/SOURCES.md) 中的 DeepSpeed 与 FSDP 链接）。

## 8. 读后自测

1. 混合精度 Adam 的 $16\Psi$ 分别由哪五类张量组成？为什么 $K=12$ 而不是 $8$？
2. All-Reduce 与 Reduce-Scatter + All-Gather 的关系是什么？为什么 Stage 1/2 的通信量仍是 $2\Psi$，而 Stage 3 是 $3\Psi$？
3. 如果模型参数量 $\Psi$ 不能被 $N_d$ 整除，分片会怎么处理？对显存和通信有什么影响？
4. 为什么本实验中 ZeRO 的 loss 和最终参数与 DP 完全一致？真实混合精度训练里可能出现哪些微小差异？
5. 激活内存为什么不会因 ZeRO-DP 自动减少？`saved_tensors_hooks` 的估计可能有哪些偏差？
6. 本实现里 Stage 3 为什么要在前向前 all-gather 参数，而 Stage 1/2 不必？反向的第二次 all-gather 是如何计入通信量的？
7. 把 `world_size` 从 4 改成 8，显存公式、每卡状态和每步通信量会如何变化？请先手算，再改配置验证。
8. FSDP 的 `FULL_SHARD`、`SHARD_GRAD_OP`、`NO_SHARD` 分别对应 ZeRO 的哪一级？为什么 FSDP 用 FlatParameter？

## 9. 运行

在仓库根目录执行：

```bash
.venv\Scripts\python.exe courses\required\02-llm-basics\06-distributed-training\impl\run.py
```

也可以先编译检查：

```bash
.venv\Scripts\python.exe -m py_compile courses\required\02-llm-basics\06-distributed-training\impl\core.py courses\required\02-llm-basics\06-distributed-training\impl\run.py
```

脚本会在 CPU 上运行 4 个模拟 rank、四种方案各 60 步，打印训练 loss、等价性检查、显存表、通信表和论文算例；结果应能在几秒内复现。相关论文、官方代码和学习链接见 [code/SOURCES.md](../code/SOURCES.md)。
