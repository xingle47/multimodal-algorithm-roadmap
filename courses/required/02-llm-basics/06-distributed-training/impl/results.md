# ZeRO-DP 机制实验运行结果

## 环境与复现命令

- 项目：`E:\proj\llm`
- 虚拟环境：`.venv`
- Python：3.13.3
- PyTorch：`2.10.0+cu130`
- 设备：CPU（脚本固定 `device=cpu`，虽然安装的是 CUDA 版 PyTorch，本实验不使用 GPU）
- 随机种子：模型 1337，合成数据 2024
- 规模：`TinyMLP(input=128, hidden=512, classes=4)`，参数量 $\Psi=330{,}756$；模拟 4 个数据并行 rank；`micro_batch=16`、`global_batch=64`、60 步；Adam，`lr=1e-3`
- 数据：脚本内用 `torch.randn` 生成的合成四分类数据（标签由 `x[:,0]`、`x[:,1]` 的符号决定），不使用外部数据或权重

```bash
.venv\Scripts\python.exe courses\required\02-llm-basics\06-distributed-training\impl\run.py
```

## 实际输出

```text
device=cpu seed=1337 torch=2.10.0+cu130
model=TinyMLP input=128 hidden=512 classes=4 params=330,756 params_per_shard=82,689
world_size=4 micro_batch=16 global_batch=64 steps=60 lr=0.001
synthetic task: four classes from the signs of x[:,0] and x[:,1]
--- training ---
scheme=dp    loss_first=1.3849 loss_last=0.4410 loss_min=0.3025 elapsed=0.55s
scheme=zero1 loss_first=1.3849 loss_last=0.4410 loss_min=0.3025 elapsed=0.41s
scheme=zero2 loss_first=1.3849 loss_last=0.4410 loss_min=0.3025 elapsed=0.38s
scheme=zero3 loss_first=1.3849 loss_last=0.4410 loss_min=0.3025 elapsed=0.38s
equivalence scheme=dp    max_abs_loss_diff=0.000e+00 max_abs_param_diff=0.000e+00
equivalence scheme=zero1 max_abs_loss_diff=0.000e+00 max_abs_param_diff=0.000e+00
equivalence scheme=zero2 max_abs_loss_diff=0.000e+00 max_abs_param_diff=0.000e+00
equivalence scheme=zero3 max_abs_loss_diff=0.000e+00 max_abs_param_diff=0.000e+00
equivalence summary: max_abs_loss_diff=0.000e+00 max_abs_param_diff=0.000e+00
--- memory (per GPU and whole system) ---
model states use the ZeRO paper's mixed-precision accounting; activation is estimated from saved tensors and is the same for all schemes
scheme  params_MB   grads_MB   optim_MB  state_per_GPU_MB  act_per_GPU_MB  total_per_GPU_MB  state_all_MB  total_all_MB
dp          0.662      0.662      3.969             5.292           0.598             5.890        21.168        23.562
zero1       0.662      0.662      0.992             2.315           0.598             2.914         9.261        11.654
zero2       0.662      0.165      0.992             1.819           0.598             2.417         7.277         9.670
zero3       0.165      0.165      0.992             1.323           0.598             1.921         5.292         7.685
activation_estimate=0.598 MB per rank (fp16 saved tensors); total includes 4 replicated copies
--- communication (fp16 elements, 2 bytes each) ---
scheme collectives                                                            per_step_MB relative_to_dp   total_MB
dp     all-reduce(grad):2Psi                                                       1.3230           1.00      79.38
zero1  reduce-scatter(grad):1Psi + all-gather(param):1Psi                          1.3230           1.00      79.38
zero2  reduce-scatter(grad):1Psi + all-gather(param):1Psi                          1.3230           1.00      79.38
zero3  all-gather(param, fwd):1Psi + all-gather(param, bwd):1Psi + reduce-scatter(grad):1Psi      1.9845           1.50     119.07
--- scaling examples (model states only, GB, decimal) ---
    params   N_d         dp      zero1      zero2      zero3
   7.5e+09    64      120.0       31.4       16.6        1.9
   1.3e+11    64     2048.0      536.0      284.0       32.0
   1.0e+12  1024    16000.0     4011.7     2013.7       15.6
note: stage-3 counts parameter gather in both forward and backward (3Psi); optimizer/activation/offload are not included in this table
```

## 验证了什么

- **训练可运行、可复现**：四种方案使用相同的初始模型、相同的 60 步合成数据和相同的 Adam 公式；逐 step 的 loss 最大差为 0，最终参数最大绝对差为 0，说明这套 ZeRO 分片/通信的模拟没有改变 DP 的数学更新。
- **loss 确实在下降**：从 1.3849 降到 0.4410（过程中最低约 0.3025），说明合成任务和优化循环是真实工作的，不是只打印公式。
- **显存公式与分片对应**：每卡模型状态为 5.292MB（DP）、2.315MB（ZeRO-1）、1.819MB（ZeRO-2）、1.323MB（ZeRO-3）；系统模型状态合计从 21.168MB 降到 5.292MB。加上由 saved-tensor 钩子估计的 0.598MB/卡激活后，每卡合计为 5.890/2.914/2.417/1.921MB，全系统为 23.562/11.654/9.670/7.685MB。激活在四个方案中相同，说明 ZeRO-DP 不消除激活复制。
- **通信代价与理论一致**：DP、ZeRO-1、ZeRO-2 每步都是 1.3230MB（$2\Psi$ 个 fp16 元素），ZeRO-3 为 1.9845MB（$3\Psi$，DP 的 1.5 倍）；60 步累计分别为 79.38MB 和 119.07MB。
- **论文算例可复算**：7.5B、64 卡时四个方案的模型状态为 120.0/31.4/16.6/1.9GB；128B、64 卡为 2048.0/536.0/284.0/32.0GB；1T、1024 卡为 16000.0/4011.7/2013.7/15.6GB。它们与论文 Table 1 的模型状态数值（四舍五入）一致；这里只有模型状态，不含激活、临时缓冲和 offload。
- **计时仅作参考**：训练段 `elapsed` 是单进程 CPU 前向/反向的时间，不包含真实 NCCL 通信；四种方案的时间差主要来自 CPU 执行波动，不能当作吞吐结论。

## 局限与复现边界

1. **显存是解析计算，不是实测峰值**：`per_gpu_state_bytes` 按论文的混合精度口径计算，训练张量实际是 fp32；单进程模拟中每个 rank 仍保留完整模型用于计算，所以本机 CPU 内存并没有真的按 $1/N_d$ 下降。激活数字来自 `saved_tensors_hooks` 的保存元素统计，再按 fp16 估算，会受视图/别名和实现影响，不是 allocator 峰值。
2. **通信是算法量，不是时间**：`comm_bytes_per_step` 只按论文的集合通信体积（$2\Psi$/$3\Psi$ 个 fp16 元素）计数，没有模拟 NCCL、bucket、预取、通信/计算重叠、拓扑或延迟；因此不能由本实验推断真实多卡吞吐或加速比。
3. **不是论文结果复现**：模型是 330,756 参数的 MLP，不是 Transformer 语言模型；没有混合精度舍入、loss scaling、activation checkpointing、offload、Stage 3 的真实分片存储、模型并行或 100B/400 GPU 规模。论文中 100B/170B 的结果、1T 容量分析和超线性扩展都不是本实验能复现的对象，详见 [impl/README.md](README.md) 与 [paper/README.md](../paper/README.md)。
