"""ZeRO-DP 机制实验核心：单进程模拟数据并行与三阶段分片（课程 06）。

本文件按 ZeRO 论文的混合精度显存口径计算模型状态：fp16 参数与梯度各
2 字节/参数，fp32 master 权重、Adam 一阶矩和二阶矩各 4 字节/参数，合计
每参数 16 字节。实际训练张量保持 fp32，以便在 CPU 上验证四种方案的数值
等价性；显存数字是论文口径的解析计算，不是本机 CUDA 显存峰值。
"""

from __future__ import annotations  # 允许在注解里使用较新的类型写法
from copy import deepcopy  # 深拷贝模型，为每个模拟 rank 准备独立副本
import torch  # 导入 PyTorch 主包
from torch import nn  # 导入 nn 命名空间，用于定义网络和层
import torch.nn.functional as F  # 导入函数式接口，使用 GELU 和交叉熵

FP16_BYTES = 2  # 混合精度训练中 fp16 参数/梯度每个元素占 2 字节
OPTIMIZER_BYTES_PER_PARAM = 12  # Adam 的 fp32 master、一阶矩、二阶矩共 3 个 4 字节状态
SCHEMES = ("dp", "zero1", "zero2", "zero3")  # 本实验对比的四种数据并行方案
COMM_FACTORS = {"dp": 2, "zero1": 2, "zero2": 2, "zero3": 3}  # 每步集合通信量相对 Ψ 的倍数
COMM_PARTS = {  # 把各方案的通信按集合原语拆开，方便打印解释
    "dp": [("all-reduce(grad)", 2)],  # 标准 DP：梯度 all-reduce，通信量 2Ψ
    "zero1": [("reduce-scatter(grad)", 1), ("all-gather(param)", 1)],  # Stage 1：聚合梯度分片再汇总参数，共 2Ψ
    "zero2": [("reduce-scatter(grad)", 1), ("all-gather(param)", 1)],  # Stage 2：通信总量与 Stage 1 相同
    "zero3": [("all-gather(param, fwd)", 1), ("all-gather(param, bwd)", 1), ("reduce-scatter(grad)", 1)],  # Stage 3：前后向各 gather 一次参数，共 3Ψ
}  # 结束方案与集合原语的映射


class TinyMLP(nn.Module):  # 小型三层 MLP，作为分布式训练的合成工作负载
    def __init__(self, input_dim: int = 128, hidden_dim: int = 512, num_classes: int = 4) -> None:  # 初始化网络结构
        super().__init__()  # 调用 nn.Module 构造函数，注册子模块
        self.fc1 = nn.Linear(input_dim, hidden_dim)  # 第一层：输入特征升到隐藏维
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)  # 第二层：隐藏维到隐藏维
        self.fc3 = nn.Linear(hidden_dim, num_classes)  # 第三层：输出 4 类 logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向：x 形状为 (B, input_dim)
        x = F.gelu(self.fc1(x))  # 第一层线性变换后接 GELU
        x = F.gelu(self.fc2(x))  # 第二层线性变换后接 GELU
        return self.fc3(x)  # 返回形状 (B, num_classes) 的 logits


def count_parameters(model: nn.Module) -> int:  # 统计可训练参数总量，论文中记为 Ψ
    return sum(p.numel() for p in model.parameters())  # 逐参数累加元素数


def flatten_params(model: nn.Module) -> torch.Tensor:  # 把全部参数拼成一维向量，便于按 rank 切片
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])  # 各参数展平后按注册顺序拼接


def flatten_grads(model: nn.Module) -> torch.Tensor:  # 把全部梯度拼成一维向量，供 reduce-scatter 使用
    grads = [p.grad.detach().reshape(-1) for p in model.parameters()]  # 取出每个参数的梯度并展平
    return torch.cat(grads)  # 按参数顺序拼成 Ψ 维向量


def load_flat_params(model: nn.Module, flat: torch.Tensor) -> None:  # 把一维参数向量写回模型（all-gather 的落地步骤）
    offset = 0  # 记录当前参数在一维向量中的起点
    for p in model.parameters():  # 按注册顺序遍历每个参数
        numel = p.numel()  # 当前参数的元素数
        p.data.copy_(flat[offset:offset + numel].view_as(p))  # 取出对应片段，恢复形状后拷贝
        offset += numel  # 起点推进到下一个参数


def make_batch(batch_size: int, input_dim: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:  # 生成一批合成四分类数据
    x = torch.randn(batch_size, input_dim, generator=generator)  # 用独立生成器采样标准正态特征
    y = (x[:, 0] > 0).long() + 2 * (x[:, 1] > 0).long()  # 用前两个特征的符号组合出 0/1/2/3 四类标签
    return x, y  # 返回特征与标签


def build_rank_batches(steps: int, world_size: int, micro_batch: int, input_dim: int, seed: int) -> list[list[tuple[torch.Tensor, torch.Tensor]]]:  # 构造 [step][rank] 的数据，所有方案共用
    generator = torch.Generator().manual_seed(seed)  # 独立随机数生成器，避免干扰全局状态
    all_batches = []  # 收集每一步的数据
    for _ in range(steps):  # 对每个训练步采样一个全局 batch
        x, y = make_batch(world_size * micro_batch, input_dim, generator)  # 采出全局 batch
        step_batches = []  # 当前步的 rank 数据列表
        for rank in range(world_size):  # 把全局 batch 分成 N 份
            start = rank * micro_batch  # 当前 rank 的起始下标
            step_batches.append((x[start:start + micro_batch], y[start:start + micro_batch]))  # 切片得到本 rank 的 micro-batch
        all_batches.append(step_batches)  # 保存当前步
    return all_batches  # 返回全部数据


def per_gpu_state_bytes(num_params: float, world_size: int, scheme: str) -> dict[str, float]:  # 按论文混合精度口径计算每卡模型状态
    optimizer_states = OPTIMIZER_BYTES_PER_PARAM * num_params  # 每个参数的完整优化器状态字节数，K=12
    if scheme == "dp":  # 标准 DP：参数、梯度、优化器状态全部复制
        return {"params": 2.0 * num_params, "grads": 2.0 * num_params, "optimizer": optimizer_states}  # 每卡 16Ψ
    if scheme == "zero1":  # Stage 1：只分片优化器状态
        return {"params": 2.0 * num_params, "grads": 2.0 * num_params, "optimizer": optimizer_states / world_size}  # 每卡 4Ψ+12Ψ/N
    if scheme == "zero2":  # Stage 2：分片优化器状态与梯度
        return {"params": 2.0 * num_params, "grads": 2.0 * num_params / world_size, "optimizer": optimizer_states / world_size}  # 每卡 2Ψ+14Ψ/N
    if scheme == "zero3":  # Stage 3：参数、梯度、优化器状态全部分片
        return {"params": 2.0 * num_params / world_size, "grads": 2.0 * num_params / world_size, "optimizer": optimizer_states / world_size}  # 每卡 16Ψ/N
    raise ValueError(f"未知方案: {scheme}")  # 防止传入不支持的方案名


def comm_bytes_per_step(num_params: float, scheme: str) -> float:  # 计算一步训练的理论集合通信字节数
    return num_params * COMM_FACTORS[scheme] * FP16_BYTES  # 乘通信倍数后按 fp16 每个元素 2 字节换算


def measure_activation_bytes(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> int:  # 用 autograd 钩子估算一次前向保存的激活字节数
    saved_elements = 0  # 累计被自动求导保存到反向图的元素数
    def pack(tensor: torch.Tensor) -> torch.Tensor:  # 前向中张量被 save_for_backward 时触发
        nonlocal saved_elements  # 声明修改外层计数变量
        saved_elements += tensor.numel()  # 累加该张量的元素数
        return tensor  # 原样返回，不增加额外拷贝
    def unpack(tensor: torch.Tensor) -> torch.Tensor:  # 反向取回保存的张量时触发
        return tensor  # 原样返回
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):  # 挂上保存张量的钩子
        logits = model(x)  # 前向传播，触发激活保存
        loss = F.cross_entropy(logits, y)  # 计算标量损失，建立反向图
        loss.backward()  # 走一遍反向，确保钩子完整生效
    return saved_elements * FP16_BYTES  # 按混合精度 fp16 激活折算字节数


def reduce_scatter_mean(grads: list[torch.Tensor], world_size: int) -> list[torch.Tensor]:  # 模拟 reduce-scatter：每个 rank 得到自己负责的梯度分片
    chunks_per_rank = [torch.tensor_split(grad, world_size) for grad in grads]  # 每个梯度各切成 N 个连续分片
    shards = []  # 收集每个 rank 负责的平均梯度分片
    for owner in range(world_size):  # 遍历分片的所有者
        pieces = [chunks[owner] for chunks in chunks_per_rank]  # 取出所有 rank 在同一位置的梯度分片
        shards.append(torch.stack(pieces).mean(dim=0))  # 对 N 份分片求平均，模拟 reduce-scatter 的归约结果
    return shards  # 返回 N 个分片，第 r 个分片由 rank r 持有


def all_gather_params(shards: list[torch.Tensor]) -> torch.Tensor:  # 模拟 all-gather：把 N 个参数分片拼接回完整参数
    return torch.cat(shards, dim=0)  # 按 rank 顺序拼成一维完整向量


def adam_update(  # 手写 Adam 更新，四种方案复用同一公式以保持可比性
    master: torch.Tensor,  # fp32 master 参数或参数分片
    first_moment: torch.Tensor,  # 一阶矩 m
    second_moment: torch.Tensor,  # 二阶矩 v
    grad: torch.Tensor,  # 归约后的平均梯度
    step: int,  # 优化器步数，从 1 开始
    lr: float,  # 学习率
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回更新后的 master、m 和 v
    first_moment = 0.9 * first_moment + 0.1 * grad  # 更新一阶矩，beta1=0.9
    second_moment = 0.999 * second_moment + 0.001 * grad * grad  # 更新二阶矩，beta2=0.999
    bias_correction1 = 1.0 - 0.9 ** step  # 一阶矩的偏差修正
    bias_correction2 = 1.0 - 0.999 ** step  # 二阶矩的偏差修正
    denom = (second_moment / bias_correction2).sqrt() + 1e-8  # 修正后开方并加 eps=1e-8
    update = (first_moment / bias_correction1) / denom  # 计算 Adam 更新方向
    master = master - lr * update  # 更新 fp32 master 参数
    return master, first_moment, second_moment  # 返回新的三个状态


def run_scheme(  # 在单进程里模拟一个方案完成全部训练
    scheme: str,  # 方案名：dp / zero1 / zero2 / zero3
    initial_model: nn.Module,  # 所有方案共享的初始模型
    batches: list[list[tuple[torch.Tensor, torch.Tensor]]],  # [step][rank] 的合成数据
    world_size: int,  # 模拟的 rank 数 N_d
    lr: float = 1e-3,  # 学习率
) -> dict:  # 返回 loss 曲线、最终参数、通信量等
    num_params = count_parameters(initial_model)  # 参数总量 Ψ
    models = [deepcopy(initial_model) for _ in range(world_size)]  # 每个 rank 一份模型副本
    initial_flat = flatten_params(models[0])  # 初始完整参数向量
    for rank in range(world_size):  # 让所有 rank 从相同参数出发
        load_flat_params(models[rank], initial_flat)  # 写回初始参数
    if scheme == "dp":  # 标准数据并行：每个 rank 保存完整 master/m/v
        masters = [initial_flat.clone() for _ in range(world_size)]  # 每个 rank 的完整 fp32 master
        first_moments = [torch.zeros_like(initial_flat) for _ in range(world_size)]  # 每个 rank 的完整一阶矩
        second_moments = [torch.zeros_like(initial_flat) for _ in range(world_size)]  # 每个 rank 的完整二阶矩
    else:  # 分片方案：每个 rank 只保存自己的 master/m/v 分片
        master_chunks = torch.tensor_split(initial_flat.clone(), world_size)  # 把 master 均分成 N 片
        masters = [chunk.clone() for chunk in master_chunks]  # 每个 rank 的 master 分片
        first_moments = [torch.zeros_like(chunk) for chunk in master_chunks]  # 每个 rank 的一阶矩分片
        second_moments = [torch.zeros_like(chunk) for chunk in master_chunks]  # 每个 rank 的二阶矩分片
        param_shards = [chunk.clone() for chunk in master_chunks]  # 每个 rank 保存的参数分片（Stage 1/2 只作占位）
    losses = []  # 记录每一步的平均训练 loss
    for step_index, step_batches in enumerate(batches, start=1):  # 逐 step 训练，step_index 从 1 开始
        if scheme == "zero3":  # Stage 3 在前向前先 all-gather 参数分片
            full_params = all_gather_params(param_shards)  # 拼接各 rank 的参数分片
            for rank in range(world_size):  # 每个 rank 都必须拿到完整参数
                load_flat_params(models[rank], full_params)  # 把完整参数临时装入模型
        # 反向传播前在真实 ZeRO-3 中还要再 all-gather 一次参数；本模拟复用已物化参数，只按 3Ψ 计入通信量。
        local_losses = []  # 收集各 rank 本步的 loss
        local_grads = []  # 收集各 rank 本步的梯度
        for rank in range(world_size):  # 各 rank 在自己的 micro-batch 上前向与反向
            x, y = step_batches[rank]  # 取出本 rank 的合成数据
            models[rank].zero_grad(set_to_none=True)  # 清空上一步梯度
            logits = models[rank](x)  # 本 rank 前向
            loss = F.cross_entropy(logits, y)  # 本 rank 的交叉熵损失
            local_losses.append(loss.detach())  # 记录 loss，不保留计算图
            loss.backward()  # 反向传播，得到本 rank 的梯度
            local_grads.append(flatten_grads(models[rank]))  # 把梯度展平成一维
        losses.append(torch.stack(local_losses).mean().item())  # 本步各 rank 平均 loss
        if scheme == "dp":  # 标准数据并行：梯度 all-reduce 后每个 rank 更新完整状态
            avg_grad = torch.stack(local_grads).mean(dim=0)  # 对 N 份梯度求平均，模拟 all-reduce
            for rank in range(world_size):  # 每个 rank 都用同一平均梯度更新
                masters[rank], first_moments[rank], second_moments[rank] = adam_update(  # 更新该 rank 的完整 master/m/v
                    masters[rank], first_moments[rank], second_moments[rank], avg_grad, step_index, lr  # 传入完整状态与平均梯度
                )  # 结束 Adam 更新
                load_flat_params(models[rank], masters[rank])  # 把更新后的 master 写回模型
        else:  # 分片方案：先 reduce-scatter 梯度，再只更新本 rank 的分片
            grad_shards = reduce_scatter_mean(local_grads, world_size)  # 归约出 N 个梯度分片
            for rank in range(world_size):  # 每个 rank 只更新自己的分片
                masters[rank], first_moments[rank], second_moments[rank] = adam_update(  # 只更新本 rank 持有的分片
                    masters[rank], first_moments[rank], second_moments[rank], grad_shards[rank], step_index, lr  # 传入分片状态与分片梯度
                )  # 结束分片 Adam 更新
            if scheme == "zero3":  # Stage 3 更新后只保留参数分片
                param_shards = [master.clone() for master in masters]  # 用更新后的 master 分片刷新参数分片
            else:  # Stage 1/2 更新后 all-gather 参数，让所有 rank 同步完整参数
                full_params = all_gather_params(masters)  # 用更新后的分片拼出完整参数
                for rank in range(world_size):  # 每个 rank 都要拿到完整参数
                    load_flat_params(models[rank], full_params)  # 把完整参数写回模型
    final_full = all_gather_params(masters) if scheme != "dp" else masters[0]  # 分片方案拼回完整参数，DP 取第一份
    comm_per_step = comm_bytes_per_step(num_params, scheme)  # 每步理论通信字节数
    return {"losses": losses, "final_params": final_full, "comm_per_step": comm_per_step, "comm_total": comm_per_step * len(batches), "num_params": num_params}  # 返回训练结果
