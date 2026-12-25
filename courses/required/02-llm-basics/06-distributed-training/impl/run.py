"""运行课程 06 的 ZeRO-DP 机制实验。

从仓库根目录运行：
    .venv\\Scripts\\python.exe courses\\required\\02-llm-basics\\06-distributed-training\\impl\\run.py

脚本在单进程 CPU 上模拟 4 个数据并行 rank，对比 DP 与 ZeRO-1/2/3 的每卡
显存、系统总显存和通信量，并验证四种方案训练出的参数是否等价。
"""

import time  # 用 perf_counter 记录每个方案的运行时间
from copy import deepcopy  # 深拷贝模型，统计激活时不影响共享的初始模型

import torch  # 导入 PyTorch

from core import (  # 从同目录 core.py 导入实验组件
    COMM_FACTORS,  # 每步通信量相对 Ψ 的倍数
    COMM_PARTS,  # 每步通信按集合原语的拆分
    SCHEMES,  # 四种方案名
    TinyMLP,  # 合成工作负载
    build_rank_batches,  # 构造 [step][rank] 的合成数据
    count_parameters,  # 参数总量 Ψ
    measure_activation_bytes,  # 激活字节数估计
    per_gpu_state_bytes,  # 每卡模型状态公式
    run_scheme,  # 运行一个方案
)  # 结束 core 导入


def to_mb(num_bytes: float) -> float:  # 字节转 MB（10^6 进制）
    return num_bytes / 1e6  # 与论文 GB 的十进制口径一致


def to_gb(num_bytes: float) -> float:  # 字节转 GB（10^9 进制）
    return num_bytes / 1e9  # 用于大模型算例


def main() -> None:  # 实验主流程
    torch.manual_seed(1337)  # 固定模型初始化种子
    torch.set_num_threads(1)  # 单线程让 CPU 小实验的数值更稳定
    device = torch.device("cpu")  # 本实验刻意在 CPU 上模拟多个 rank
    world_size = 4  # 模拟的数据并行 rank 数 N_d
    micro_batch = 16  # 每个 rank 的 micro-batch
    steps = 60  # 训练步数
    lr = 1e-3  # 学习率
    input_dim = 128  # 输入特征维度
    hidden_dim = 512  # 隐藏层宽度
    data_seed = 2024  # 合成数据的随机种子

    model = TinyMLP(input_dim=input_dim, hidden_dim=hidden_dim, num_classes=4).to(device)  # 构造初始模型
    num_params = count_parameters(model)  # 统计参数量 Ψ
    print(f"device={device} seed=1337 torch={torch.__version__}")  # 打印设备、种子和 PyTorch 版本
    print(f"model=TinyMLP input={input_dim} hidden={hidden_dim} classes=4 params={num_params:,} params_per_shard={num_params / world_size:,.0f}")  # 打印模型配置与参数量
    print(f"world_size={world_size} micro_batch={micro_batch} global_batch={world_size * micro_batch} steps={steps} lr={lr}")  # 打印数据并行配置
    print("synthetic task: four classes from the signs of x[:,0] and x[:,1]")  # 说明合成任务

    batches = build_rank_batches(steps, world_size, micro_batch, input_dim, data_seed)  # 预先生成所有 step 的数据
    results = {}  # 保存各方案的训练结果
    print("--- training ---")  # 训练结果分隔标题
    for scheme in SCHEMES:  # 依次运行四种方案
        start = time.perf_counter()  # 记录开始时间
        results[scheme] = run_scheme(scheme, model, batches, world_size, lr)  # 运行该方案
        elapsed = time.perf_counter() - start  # 计算耗时
        losses = results[scheme]["losses"]  # 取出 loss 曲线
        print(f"scheme={scheme:5s} loss_first={losses[0]:.4f} loss_last={losses[-1]:.4f} loss_min={min(losses):.4f} elapsed={elapsed:.2f}s")  # 打印该方案的 loss 和耗时

    ref = results["dp"]  # 以标准 DP 作为数值参照
    max_loss_diff = 0.0  # 记录所有方案与 DP 的最大 loss 差
    max_param_diff = 0.0  # 记录所有方案与 DP 的最终参数最大绝对差
    for scheme in SCHEMES:  # 逐个方案与 DP 对比
        loss_diff = max(abs(a - b) for a, b in zip(ref["losses"], results[scheme]["losses"]))  # 逐步比较 loss
        param_diff = torch.max(torch.abs(ref["final_params"] - results[scheme]["final_params"])).item()  # 比较最终参数
        max_loss_diff = max(max_loss_diff, loss_diff)  # 更新最大 loss 差
        max_param_diff = max(max_param_diff, param_diff)  # 更新最大参数差
        print(f"equivalence scheme={scheme:5s} max_abs_loss_diff={loss_diff:.3e} max_abs_param_diff={param_diff:.3e}")  # 打印单个方案的等价性检查
    print(f"equivalence summary: max_abs_loss_diff={max_loss_diff:.3e} max_abs_param_diff={max_param_diff:.3e}")  # 打印整体等价性

    probe = deepcopy(model)  # 复制一份初始模型专门做一次前向反向
    probe.zero_grad(set_to_none=True)  # 清空探针模型梯度
    activation_bytes = measure_activation_bytes(probe, batches[0][0][0], batches[0][0][1])  # 统计单卡一次 micro-batch 的激活
    print("--- memory (per GPU and whole system) ---")  # 显存标题
    print("model states use the ZeRO paper's mixed-precision accounting; activation is estimated from saved tensors and is the same for all schemes")  # 说明显存口径
    print(f"{'scheme':<6} {'params_MB':>10} {'grads_MB':>10} {'optim_MB':>10} {'state_per_GPU_MB':>17} {'act_per_GPU_MB':>15} {'total_per_GPU_MB':>17} {'state_all_MB':>13} {'total_all_MB':>13}")  # 显存表头
    for scheme in SCHEMES:  # 每个方案输出一行
        parts = per_gpu_state_bytes(num_params, world_size, scheme)  # 计算每卡模型状态各项
        state_per_gpu = sum(parts.values())  # 每卡模型状态合计
        total_per_gpu = state_per_gpu + activation_bytes  # 加上激活后的每卡显存
        print(f"{scheme:<6} {to_mb(parts['params']):10.3f} {to_mb(parts['grads']):10.3f} {to_mb(parts['optimizer']):10.3f} {to_mb(state_per_gpu):17.3f} {to_mb(activation_bytes):15.3f} {to_mb(total_per_gpu):17.3f} {to_mb(state_per_gpu * world_size):13.3f} {to_mb(total_per_gpu * world_size):13.3f}")  # 打印该方案显存行
    print(f"activation_estimate={to_mb(activation_bytes):.3f} MB per rank (fp16 saved tensors); total includes {world_size} replicated copies")  # 说明激活口径与系统合计

    print("--- communication (fp16 elements, 2 bytes each) ---")  # 通信标题
    print(f"{'scheme':<6} {'collectives':<70} {'per_step_MB':>11} {'relative_to_dp':>14} {'total_MB':>10}")  # 通信表头
    for scheme in SCHEMES:  # 每个方案输出一行
        breakdown = " + ".join(f"{name}:{factor}Psi" for name, factor in COMM_PARTS[scheme])  # 拼接集合原语说明
        per_step = results[scheme]["comm_per_step"]  # 取出每步通信字节数
        relative = COMM_FACTORS[scheme] / COMM_FACTORS["dp"]  # 相对 DP 的通信倍数
        total = results[scheme]["comm_total"]  # 取出训练总通信字节数
        print(f"{scheme:<6} {breakdown:<70} {to_mb(per_step):11.4f} {relative:14.2f} {to_mb(total):10.2f}")  # 打印该方案通信行

    print("--- scaling examples (model states only, GB, decimal) ---")  # 大模型算例标题
    print(f"{'params':>10} {'N_d':>5} {'dp':>10} {'zero1':>10} {'zero2':>10} {'zero3':>10}")  # 算例表头
    for param_count, dp_degree in [(7.5e9, 64), (128e9, 64), (1e12, 1024)]:  # 三个论文典型算例
        row = []  # 当前算例的四个数值
        for scheme in SCHEMES:  # 对每种方案套公式
            state = sum(per_gpu_state_bytes(param_count, dp_degree, scheme).values())  # 每卡模型状态字节
            row.append(to_gb(state))  # 转成 GB
        print(f"{param_count:10.1e} {dp_degree:5d} {row[0]:10.1f} {row[1]:10.1f} {row[2]:10.1f} {row[3]:10.1f}")  # 打印一行算例
    print("note: stage-3 counts parameter gather in both forward and backward (3Psi); optimizer/activation/offload are not included in this table")  # 算例口径注释


if __name__ == "__main__":  # 只有直接执行时才运行实验
    main()  # 启动实验
