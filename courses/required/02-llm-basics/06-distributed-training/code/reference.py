"""课程 06 的 PyTorch 参考实现：ZeRO-DP 的分片、归约与更新。

本文件与 impl/core.py 同源，但省去了模型前向/反向，只保留数据并行训练中
最关键的“梯度 -> 分片 -> Adam -> 参数同步”部分，便于阅读。显存按论文的
混合精度 Adam 口径（K=12）计算；训练张量本身使用 fp32。

实际训练时，local_grads[r] 是第 r 个 rank 在本地 micro-batch 上反向得到的
展平梯度。DP 对全部梯度做平均；ZeRO 用 reduce-scatter 得到每个 rank 负责的
分片，只更新该分片的优化器状态，再按 stage 决定是否 all-gather 参数。
"""

from __future__ import annotations
from typing import Literal
import torch

Stage = Literal["dp", "zero1", "zero2", "zero3"]
K = 12  # fp32 master、一阶矩、二阶矩各 4 字节，合计每参数 12 字节
FP16_BYTES = 2  # fp16 参数/梯度每个元素 2 字节


def per_gpu_state_bytes(num_params: int, world_size: int, stage: Stage) -> dict[str, float]:
    """返回每卡模型状态中 params/grads/optimizer 三项的字节数。"""
    params = 2.0 * num_params  # fp16 参数
    grads = 2.0 * num_params  # fp16 梯度
    optimizer = 12.0 * num_params  # fp32 master + 一阶矩 + 二阶矩
    if stage == "dp":  # 标准数据并行：三项全部复制
        return {"params": params, "grads": grads, "optimizer": optimizer}
    if stage == "zero1":  # Stage 1：只分片优化器状态
        return {"params": params, "grads": grads, "optimizer": optimizer / world_size}
    if stage == "zero2":  # Stage 2：分片优化器状态与梯度
        return {"params": params, "grads": grads / world_size, "optimizer": optimizer / world_size}
    return {"params": params / world_size, "grads": grads / world_size, "optimizer": optimizer / world_size}  # Stage 3：全部分片


def comm_bytes_per_step(num_params: int, stage: Stage) -> float:
    """按论文口径返回每步集合通信的字节数（fp16）。"""
    factor = {"dp": 2, "zero1": 2, "zero2": 2, "zero3": 3}[stage]  # 通信量相对 Ψ 的倍数
    return factor * num_params * FP16_BYTES  # 乘 fp16 每元素字节数


def reduce_scatter_mean(grads: list[torch.Tensor], world_size: int) -> list[torch.Tensor]:
    """模拟 reduce-scatter：每个 rank 只得到自己负责的平均梯度分片。"""
    chunks = [torch.tensor_split(grad, world_size) for grad in grads]  # 每个梯度切成 N 个连续分片
    return [torch.stack([chunk[owner] for chunk in chunks]).mean(dim=0) for owner in range(world_size)]  # 对同一位置分片求平均


def all_gather(shards: list[torch.Tensor]) -> torch.Tensor:
    """模拟 all-gather：把 N 个分片拼回完整参数向量。"""
    return torch.cat(shards, dim=0)  # 按 rank 顺序拼接即可


def adam_update(
    master: torch.Tensor,
    first_moment: torch.Tensor,
    second_moment: torch.Tensor,
    grad: torch.Tensor,
    step: int,
    lr: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """手写 Adam，四种方案使用完全相同的更新公式。"""
    first_moment = 0.9 * first_moment + 0.1 * grad  # 一阶矩，beta1=0.9
    second_moment = 0.999 * second_moment + 0.001 * grad * grad  # 二阶矩，beta2=0.999
    m_hat = first_moment / (1.0 - 0.9**step)  # 一阶矩偏差修正
    v_hat = second_moment / (1.0 - 0.999**step)  # 二阶矩偏差修正
    master = master - lr * m_hat / (v_hat.sqrt() + 1e-8)  # 更新 fp32 master
    return master, first_moment, second_moment  # 返回更新后的三个状态


def zero_step(
    stage: Stage,
    local_grads: list[torch.Tensor],
    masters: list[torch.Tensor],
    first_moments: list[torch.Tensor],
    second_moments: list[torch.Tensor],
    step: int,
    lr: float = 1e-3,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], torch.Tensor | None]:
    """在单进程里模拟一个优化器步。

    DP 时 masters/first_moments/second_moments 是每个 rank 的完整向量；
    ZeRO 时它们是每个 rank 的分片。返回更新后的状态与完整参数：Stage 3
    返回 None，因为更新后参数只以分片形式存在，下一次前向才需要 all-gather。
    """
    world_size = len(local_grads)  # 模拟的数据并行度
    if stage == "dp":  # 标准数据并行：all-reduce 完整梯度
        avg_grad = torch.stack(local_grads).mean(dim=0)  # 每个 rank 都拿到同样的平均梯度
        for rank in range(world_size):  # 每个 rank 更新自己的完整副本
            masters[rank], first_moments[rank], second_moments[rank] = adam_update(
                masters[rank], first_moments[rank], second_moments[rank], avg_grad, step, lr
            )
        return masters, first_moments, second_moments, masters[0]  # DP 不需要同步参数

    grad_shards = reduce_scatter_mean(local_grads, world_size)  # 得到每个 rank 负责的梯度分片
    for rank in range(world_size):  # 每个 rank 只更新自己的参数分片
        masters[rank], first_moments[rank], second_moments[rank] = adam_update(
            masters[rank], first_moments[rank], second_moments[rank], grad_shards[rank], step, lr
        )
    if stage == "zero3":  # Stage 3 更新后保留分片，等待下一次前向再 gather
        return masters, first_moments, second_moments, None
    full_params = all_gather(masters)  # Stage 1/2 更新后 all-gather，恢复完整参数
    return masters, first_moments, second_moments, full_params


if __name__ == "__main__":  # 最小演示：四种方案做一步更新后应得到相同参数
    torch.manual_seed(0)  # 固定随机种子
    world_size = 4  # 模拟 4 个 rank
    num_params = 8  # 演示用的扁平参数长度
    initial = torch.randn(num_params)  # 初始参数
    local_grads = [torch.randn(num_params) for _ in range(world_size)]  # 各 rank 的本地梯度
    results: dict[str, torch.Tensor] = {}  # 保存各方案的完整参数
    for stage in ("dp", "zero1", "zero2", "zero3"):  # 依次跑四种方案
        if stage == "dp":  # DP 保存完整状态
            masters = [initial.clone() for _ in range(world_size)]  # 每 rank 的完整 master
            first = [torch.zeros(num_params) for _ in range(world_size)]  # 每 rank 的一阶矩
            second = [torch.zeros(num_params) for _ in range(world_size)]  # 每 rank 的二阶矩
        else:  # ZeRO 各 rank 只保存分片
            shards = torch.tensor_split(initial, world_size)  # 把初始参数切成 N 片
            masters = [shard.clone() for shard in shards]  # 每 rank 的 master 分片
            first = [torch.zeros_like(shard) for shard in shards]  # 每 rank 的一阶矩分片
            second = [torch.zeros_like(shard) for shard in shards]  # 每 rank 的二阶矩分片
        masters, first, second, full_params = zero_step(stage, local_grads, masters, first, second, step=1, lr=0.01)  # 走一步
        if full_params is None:  # Stage 3 需要把分片拼起来比较
            full_params = all_gather(masters)  # 仅用于演示比较
        results[stage] = full_params  # 保存完整参数
        print(stage, full_params)  # 打印该方案的参数
    print("max diff zero3 vs dp:", (results["zero3"] - results["dp"]).abs().max().item())  # 应接近 0
