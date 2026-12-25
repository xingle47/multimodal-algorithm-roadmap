"""Paged KV cache, block table and continuous batching mechanisms for VLM serving.

This is mechanism-level teaching code. A float tensor simulates paged KV memory,
a block table maps logical token positions to physical slots, and a discrete-step
simulator compares continuous with static batching. Small helpers cover the VLM
side: visual-token budget, KV memory and prefill compute. No weights, no network.
"""

from __future__ import annotations  # 允许类型注解延迟求值
from dataclasses import dataclass  # 用数据类组织配置、请求和结果
import math  # 向上取整与开方
import torch  # 用张量模拟 KV 存储、索引和注意力


@dataclass(frozen=True)  # 不可变配置，多个实验可以安全共享
class CacheConfig:  # KV cache 的形状与精度配置
    block_size: int = 16  # 每个物理 block 可容纳的 token 槽位数
    num_layers: int = 2  # Transformer 层数
    num_kv_heads: int = 4  # KV 注意力头数
    head_dim: int = 64  # 每个头的维度
    dtype_bytes: int = 2  # 每个元素字节数，2 表示 fp16

    @property  # 暴露为只读计算属性
    def bytes_per_token(self) -> int:  # 每个 token 在所有层上的 K+V 字节数
        per_layer = 2 * self.num_kv_heads * self.head_dim * self.dtype_bytes  # K 和 V 各一份
        return per_layer * self.num_layers  # 再乘以层数


class PagedKVCache:  # 用 block table 管理非连续 KV 物理块
    def __init__(self, config: CacheConfig, num_blocks: int) -> None:  # 初始化物理块池
        self.config = config  # 保存 shape 与精度配置
        self.num_blocks = num_blocks  # 物理块总数
        self.total_slots = num_blocks * config.block_size  # 总槽位数
        shape = (config.num_layers, 2, self.total_slots, config.num_kv_heads, config.head_dim)  # 层、K/V、槽位、头、维度
        self.storage = torch.zeros(shape, dtype=torch.float32)  # 用一块稀疏大张量模拟显存池
        self.block_tables: dict[int, list[int]] = {}  # 每个序列的逻辑块到物理块映射
        self.free_blocks: list[int] = list(range(num_blocks))  # 空闲物理块
        self.seq_lengths: dict[int, int] = {}  # 每个序列已写入的 token 数

    def allocate(self, seq_id: int, num_tokens: int) -> None:  # 为新请求预留初始块
        need = math.ceil(num_tokens / self.config.block_size)  # 初始 token 需要的块数
        if need > len(self.free_blocks):  # 空闲块不够就失败
            raise RuntimeError("not enough free KV blocks")  # 真实引擎会等待或抢占
        blocks = [self.free_blocks.pop(0) for _ in range(need)]  # 顺序取块，模拟首个空闲块分配
        self.block_tables[seq_id] = blocks  # 建立 block table
        self.seq_lengths[seq_id] = 0  # 此时还没有写入 token

    def ensure_capacity(self, seq_id: int, num_tokens: int) -> None:  # 确保能容纳 num_tokens 个位置
        blocks = self.block_tables[seq_id]  # 当前序列的 block table
        needed = math.ceil(num_tokens / self.config.block_size)  # 需要的块数
        while len(blocks) < needed:  # 跨过块边界时按需补块
            if not self.free_blocks:  # 没有空闲块则报错
                raise RuntimeError("not enough free KV blocks")  # 真实引擎可能选择抢占
            blocks.append(self.free_blocks.pop(0))  # 追加一个物理块

    def _slots(self, seq_id: int, start: int, count: int) -> torch.Tensor:  # 逻辑位置到物理槽位的映射
        table = torch.tensor(self.block_tables[seq_id], dtype=torch.long)  # block table 转为张量
        positions = torch.arange(start, start + count)  # 要定位的逻辑 token 位置
        block_idx = positions // self.config.block_size  # 每个位置属于第几个逻辑块
        offset = positions % self.config.block_size  # 块内偏移
        physical = table[block_idx]  # 查表得到物理块号
        return physical * self.config.block_size + offset  # 物理块号×块大小+偏移

    def write(self, seq_id: int, keys: torch.Tensor, values: torch.Tensor) -> None:  # 追加一段 token 的全部层 KV
        layers = keys.shape[0]  # 层数
        count = keys.shape[1]  # 本次写入的 token 数
        assert layers == self.config.num_layers, "keys 的层数应与配置一致"  # 防止层数写错
        start = self.seq_lengths[seq_id]  # 从现有长度开始写
        total = start + count  # 写入后的总长度
        self.ensure_capacity(seq_id, total)  # 必要时补齐物理块
        slots = self._slots(seq_id, start, count)  # 每个 token 对应的物理槽位
        for layer in range(layers):  # 逐层写入 K 和 V
            self.storage[layer, 0, slots] = keys[layer]  # 高级索引按槽位散度写入 K
            self.storage[layer, 1, slots] = values[layer]  # 同样写入 V
        self.seq_lengths[seq_id] = total  # 整段 KV 写完后只更新一次长度

    def read(self, seq_id: int, layer: int) -> tuple[torch.Tensor, torch.Tensor]:  # 按 block table 拼回 K/V
        count = self.seq_lengths[seq_id]  # 该序列当前 token 数
        slots = self._slots(seq_id, 0, count)  # 全部逻辑位置的物理槽位
        key = self.storage[layer, 0, slots]  # (n, H, D)：该层每个 token 的 K
        value = self.storage[layer, 1, slots]  # (n, H, D)：该层每个 token 的 V
        return key, value  # 返回拼好的 K 和 V

    def release(self, seq_id: int) -> None:  # 请求结束，归还物理块
        blocks = self.block_tables.pop(seq_id, None)  # 取出并删除 block table
        self.seq_lengths.pop(seq_id, None)  # 删除长度记录
        if blocks is not None:  # 序列存在时才归还
            for block in blocks:  # 逐个块归还
                self.free_blocks.append(block)  # 放回空闲列表
        self.free_blocks.sort()  # 排序只是为了实验输出稳定

    def used_blocks(self) -> int:  # 已分配的物理块数
        return self.num_blocks - len(self.free_blocks)  # 总数减空闲数


def paged_attention(cache: PagedKVCache, seq_id: int, layer: int, query: torch.Tensor) -> torch.Tensor:  # 用分页存储计算注意力
    key, value = cache.read(seq_id, layer)  # (n_kv, H, D)：读回该层 K 和 V
    key = key.transpose(0, 1)  # (H, n_kv, D)：把头维放到最前
    value = value.transpose(0, 1)  # (H, n_kv, D)：与 K 对齐
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(cache.config.head_dim)  # (H, n_q, n_kv)：缩放点积分数
    weights = torch.softmax(scores, dim=-1)  # 对历史 token 维归一化
    return torch.matmul(weights, value)  # (H, n_q, D)：加权求和得到注意力输出


@dataclass(frozen=True)  # 内存对比结果
class MemoryReport:  # 连续预留与分页分配的对比
    actual_tokens: int  # 所有请求真实需要的 token 数
    naive_reserved_tokens: int  # 连续预留方案按 max_len 预留的 token 数
    paged_slots: int  # 分页方案实际占用的槽位数
    bytes_per_token: int  # 每个 token 的 KV 字节数

    @property  # 连续预留方案的空置比例
    def naive_waste_ratio(self) -> float:  # 从未使用的预留槽位占比
        return 1.0 - self.actual_tokens / self.naive_reserved_tokens  # 1 减实际利用率

    @property  # 分页方案的内部碎片比例
    def paged_internal_frag(self) -> float:  # 块内未使用槽位占比
        return 1.0 - self.actual_tokens / self.paged_slots  # 1 减实际占用率

    @property  # 连续预留方案的 KV 字节数
    def naive_bytes(self) -> int:  # 预留 token 数乘以单 token 字节
        return self.naive_reserved_tokens * self.bytes_per_token  # 预留显存

    @property  # 分页方案的 KV 字节数
    def paged_bytes(self) -> int:  # 实际块槽位乘以单 token 字节
        return self.paged_slots * self.bytes_per_token  # 分页显存


def compare_allocation(lengths: list[int], block_size: int, max_len: int, bytes_per_token: int) -> MemoryReport:  # 汇总两种分配的内存
    actual = sum(lengths)  # 真实 token 总数
    reserved = len(lengths) * max_len  # 连续方案为每个请求预留 max_len
    paged = sum(math.ceil(length / block_size) * block_size for length in lengths)  # 分页方案按块向上取整
    return MemoryReport(actual, reserved, paged, bytes_per_token)  # 返回对比报告


@dataclass(frozen=True)  # 一个合成请求
class Request:  # 调度器输入
    req_id: int  # 请求编号
    arrival: int  # 到达的 engine step
    prompt_len: int  # prompt 的 token 数
    max_new_tokens: int  # 最多生成多少 token


@dataclass(frozen=True)  # 一个请求的完成记录
class Completion:  # 调度输出
    req_id: int  # 请求编号
    arrival: int  # 到达时刻
    ttft: int  # 首 token 延迟：到达 -> prefill 完成
    latency: int  # 完成延迟：到达 -> 生成结束
    generated: int  # 实际生成的 token 数


@dataclass(frozen=True)  # 整个调度实验的结果
class ScheduleResult:  # 用于打印与比较
    name: str  # 方案名称
    completions: tuple[Completion, ...]  # 每个请求的完成记录
    total_steps: int  # 引擎总步数
    peak_blocks: int  # 峰值占用的块数

    @property  # 平均吞吐
    def throughput(self) -> float:  # 每个 engine step 平均生成的 token 数
        total = sum(item.generated for item in self.completions)  # 所有请求生成的 token 总数
        return total / self.total_steps  # 除以引擎总步数

    @property  # 平均首 token 延迟
    def avg_ttft(self) -> float:  # 所有请求 TTFT 的平均值
        total = sum(item.ttft for item in self.completions)  # 累加 TTFT
        return total / len(self.completions)  # 除以请求数

    @property  # 平均完成延迟
    def avg_latency(self) -> float:  # 所有请求端到端延迟的平均值
        total = sum(item.latency for item in self.completions)  # 累加完成延迟
        return total / len(self.completions)  # 除以请求数


@dataclass  # 调度器内部状态，可变
class _SeqState:  # 单个运行中序列的状态
    request: Request  # 原始请求
    blocks: int = 0  # 已占用物理块数
    prefill_remaining: int = 0  # 还没 prefill 的 prompt token 数
    generated: int = 0  # 已生成的 token 数
    ttft: int = 0  # prefill 完成时记录的首 token 延迟


def continuous_batching(requests: list[Request], block_size: int, num_blocks: int, max_batch: int, prefill_tokens_per_step: int) -> ScheduleResult:  # 迭代级连续批处理
    waiting = sorted(requests, key=lambda item: (item.arrival, item.req_id))  # 按到达时间排序等待队列
    running: list[_SeqState] = []  # 当前占用 batch 槽位的序列
    free = num_blocks  # 空闲物理块数
    peak = 0  # 峰值已用块数
    completions: list[Completion] = []  # 完成请求
    step = 0  # engine step 计数
    while waiting or running:  # 还有请求未完成就继续
        admitted = 0  # 本步新接入的请求数
        while waiting and len(running) < max_batch and waiting[0].arrival <= step:  # 队列首请求已到达且 batch 未满
            request = waiting[0]  # 查看队首请求
            need = math.ceil(request.prompt_len / block_size)  # prompt 需要的块数
            if need > free:  # 块不够就先不接入
                break  # 等待下一迭代
            waiting.pop(0)  # 从等待队列移除
            free -= need  # 扣掉 prompt 占用的块
            peak = max(peak, num_blocks - free)  # 更新峰值
            state = _SeqState(request=request, blocks=need, prefill_remaining=request.prompt_len)  # 建运行状态
            running.append(state)  # 放入运行列表
            admitted += 1  # 本步接入数加一
        progressed = False  # 本步是否有序列推进
        survivors: list[_SeqState] = []  # 本步之后仍运行的序列
        for state in running:  # 遍历运行中的序列
            if state.prefill_remaining > 0:  # 还处于 prefill 阶段
                used = min(state.prefill_remaining, prefill_tokens_per_step)  # 本步能消化多少 prompt token
                state.prefill_remaining -= used  # 扣掉已 prefill 的 token
                progressed = True  # prefill 有推进
                if state.prefill_remaining == 0:  # prompt 全部处理完
                    state.ttft = step + 1 - state.request.arrival  # 记录 prefill 完成时刻作为首 token 延迟
                survivors.append(state)  # 继续保留
            else:  # 已经进入 decode 阶段
                generated_after = state.generated + 1  # 本步生成后的 token 数
                need_total = state.request.prompt_len + generated_after  # 需要的总位置数
                need_blocks = math.ceil(need_total / block_size)  # 需要的块数
                extra = need_blocks - state.blocks  # 还要新增几个块
                if extra > 0 and extra <= free:  # 有足够空闲块就扩展
                    state.blocks += extra  # 记录新增块
                    free -= extra  # 扣空闲块
                    peak = max(peak, num_blocks - free)  # 更新峰值
                elif extra > 0:  # 没有足够块
                    survivors.append(state)  # 本步不能生成，下步再试
                    continue  # 跳过这个序列
                state.generated = generated_after  # 更新已生成数
                progressed = True  # decode 有推进
                if state.generated == state.request.max_new_tokens:  # 生成到上限
                    free += state.blocks  # 归还该序列全部块
                    latency = step + 1 - state.request.arrival  # 计算端到端延迟
                    completion = Completion(state.request.req_id, state.request.arrival, state.ttft, latency, state.generated)  # 记录完成信息
                    completions.append(completion)  # 收集完成请求
                else:  # 还需要继续生成
                    survivors.append(state)  # 保留状态
        running = survivors  # 进入下一步的运行集合
        step += 1  # 步数加一
        if not progressed and admitted == 0:  # 没有推进也没有新接入
            if not running and waiting:  # 引擎空闲，只是在等下一个请求到达
                step = max(step, waiting[0].arrival)  # 把时钟直接跳到下一到达时刻
                continue  # 不退出，继续尝试接入
            break  # 其他情况说明资源卡死，退出避免死循环
    return ScheduleResult("continuous_batching", tuple(completions), step, peak)  # 返回调度结果


def static_batching(requests: list[Request], block_size: int, num_blocks: int, max_batch: int, prefill_tokens_per_step: int) -> ScheduleResult:  # 静态分批：整批同起同停
    ordered = sorted(requests, key=lambda item: (item.arrival, item.req_id))  # 按到达时间排序
    completions: list[Completion] = []  # 完成请求
    peak = 0  # 峰值已用块数
    step = 0  # 上一批结束的 engine step
    for start in range(0, len(ordered), max_batch):  # 每 max_batch 个请求一批
        batch = ordered[start : start + max_batch]  # 截取一批
        latest_arrival = max(item.arrival for item in batch)  # 等这批最后一个请求到达
        batch_start = max(step, latest_arrival)  # 本批开始时刻
        prefill_steps = max(math.ceil(item.prompt_len / prefill_tokens_per_step) for item in batch)  # 批内最长 prefill
        decode_steps = max(item.max_new_tokens for item in batch)  # 批内最长生成
        needed = sum(math.ceil((item.prompt_len + item.max_new_tokens) / block_size) for item in batch)  # 整批预留的块
        peak = max(peak, needed)  # 更新峰值
        end = batch_start + prefill_steps + decode_steps  # 整批结束时刻
        for item in batch:  # 批内每个请求
            ttft = batch_start + prefill_steps - item.arrival  # 首 token 延迟
            latency = end - item.arrival  # 端到端延迟，包含等待与其他请求的尾巴
            completions.append(Completion(item.req_id, item.arrival, ttft, latency, item.max_new_tokens))  # 记录完成信息
        step = end  # 下一批最早在此之后开始
    return ScheduleResult("static_batching", tuple(completions), step, peak)  # 返回调度结果


def visual_token_count(width: int, height: int, patch_size: int, merge_size: int) -> int:  # 估算一张图的视觉 token 数
    patches_w = math.ceil(width / patch_size)  # 宽度方向的 patch 数
    patches_h = math.ceil(height / patch_size)  # 高度方向的 patch 数
    patches = patches_w * patches_h  # 总 patch 数
    return math.ceil(patches / (merge_size * merge_size))  # 做空间合并后得到 token 数


def prefill_flops(tokens: int, model_params: float, num_layers: int, num_heads: int, head_dim: int) -> float:  # 粗略估算 prefill 计算量
    linear = 2.0 * model_params * tokens  # 线性层约占 2×参数×token
    attention = 4.0 * num_layers * tokens * tokens * (num_heads * head_dim)  # QK^T 与 AV 的二次项
    return linear + attention  # 两部分相加


def max_concurrent_images(visual_tokens: int, text_tokens: int, bytes_per_token: int, budget_gib: float) -> int:  # KV 预算下最多并发多少张图
    per_image_bytes = (visual_tokens + text_tokens) * bytes_per_token  # 单个图文请求的 KV 字节数
    budget_bytes = budget_gib * (1024 ** 3)  # GiB 转字节
    return int(budget_bytes // per_image_bytes)  # 向下取整
