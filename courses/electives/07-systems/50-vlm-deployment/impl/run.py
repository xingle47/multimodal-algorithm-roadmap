"""Run the PagedAttention and VLM serving mechanism experiments.

From the repository root:
    .venv\\Scripts\\python courses\\electives\\07-systems\\50-vlm-deployment\\impl\\run.py
"""

from __future__ import annotations  # 允许类型注解延迟求值
import math  # 注意力缩放和向上取整
import sys  # 把标准输出固定为 UTF-8，避免中文标题乱码
import torch  # 用张量模拟 KV cache 与注意力
from core import CacheConfig  # KV cache 配置
from core import PagedKVCache  # 分页 KV 存储
from core import Request  # 调度请求
from core import compare_allocation  # 内存浪费对比
from core import continuous_batching  # 连续批处理模拟
from core import static_batching  # 静态批处理模拟
from core import paged_attention  # 分页注意力
from core import visual_token_count  # 视觉 token 估算
from core import prefill_flops  # prefill 计算量估算
from core import max_concurrent_images  # KV 预算下的并发图片数


def experiment_paged_attention() -> None:  # 验证分页读写与连续 KV 数学等价
    config = CacheConfig(block_size=4, num_layers=2, num_kv_heads=3, head_dim=8)  # 小配置，容易跨块
    cache = PagedKVCache(config, num_blocks=24)  # 24 个物理块
    seq_a, seq_b = 0, 1  # 两个交替分配的序列
    cache.allocate(seq_a, 6)  # A 初始占 2 块
    cache.allocate(seq_b, 8)  # B 占 2 块，让 A 后续扩展块不连续
    generator = torch.Generator().manual_seed(11)  # 固定随机数生成器
    key_a = torch.randn(config.num_layers, 13, config.num_kv_heads, config.head_dim, generator=generator)  # A 共 13 个 token
    value_a = torch.randn_like(key_a)  # A 的 V 同形状
    key_b = torch.randn(config.num_layers, 8, config.num_kv_heads, config.head_dim, generator=generator)  # B 共 8 个 token
    value_b = torch.randn_like(key_b)  # B 的 V
    cache.write(seq_a, key_a[:, :6], value_a[:, :6])  # A 的前 6 个 token，所有层一次写入
    cache.write(seq_b, key_b, value_b)  # B 的 8 个 token
    cache.write(seq_a, key_a[:, 6:], value_a[:, 6:])  # A 剩余 7 个 token，跨到新块
    block_table = cache.block_tables[seq_a]  # 查看 A 的物理块布局
    key_read, value_read = cache.read(seq_a, 0)  # 读回第 0 层 K/V
    query = torch.randn(config.num_kv_heads, 1, config.head_dim, generator=generator)  # 一个 decode 查询
    out = paged_attention(cache, seq_a, 0, query)  # 分页路径的注意力输出
    key = key_a[0].transpose(0, 1)  # (H, 13, D) 连续参考 K
    value = value_a[0].transpose(0, 1)  # (H, 13, D) 连续参考 V
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(config.head_dim)  # (H, 1, 13)：一个 query 对 13 个历史 token 的分数
    reference = torch.matmul(torch.softmax(scores, dim=-1), value)  # (H, 1, D)：dense 参考注意力输出
    max_diff = (out - reference).abs().max().item()  # 两种路径的最大绝对差
    print("== 1. PagedAttention block table 与数学等价性 ==")  # 小节标题
    print(f"block_size={config.block_size} A_block_table={block_table} A_len={cache.seq_lengths[seq_a]}")  # 展示非连续映射
    print(f"read_K_shape={tuple(key_read.shape)} read_V_shape={tuple(value_read.shape)} out_shape={tuple(out.shape)}")  # 展示读回形状
    print(f"max_abs_diff_paged_vs_dense={max_diff:.2e}")  # 应接近 0


def experiment_memory_waste() -> None:  # 对比连续预留与分页分配的内存浪费
    config = CacheConfig(block_size=16, num_layers=32, num_kv_heads=8, head_dim=128)  # 接近 7B 级 GQA 的 KV 形状
    lengths = [16 + (index * 37) % 400 for index in range(64)]  # 固定的 64 个不同长度
    report = compare_allocation(lengths, config.block_size, 1024, config.bytes_per_token)  # 连续方案按 max_len=1024 预留
    print("== 2. 连续预留 vs 分页分配 ==")  # 小节标题
    print(f"requests={len(lengths)} actual_tokens={report.actual_tokens} naive_reserved={report.naive_reserved_tokens} paged_slots={report.paged_slots}")  # 三个 token 规模
    print(f"bytes_per_token={config.bytes_per_token} naive_GiB={report.naive_bytes / 1024 ** 3:.2f} paged_GiB={report.paged_bytes / 1024 ** 3:.2f}")  # KV 字节数
    print(f"naive_waste_ratio={report.naive_waste_ratio:.3f} paged_internal_frag={report.paged_internal_frag:.3f}")  # 两种浪费比例


def experiment_scheduling() -> None:  # 模拟连续批处理与静态批处理
    generator = torch.Generator().manual_seed(7)  # 固定请求 trace
    prompt = torch.randint(32, 193, (48,), generator=generator)  # 48 个 prompt 长度
    generated = torch.randint(8, 65, (48,), generator=generator)  # 48 个生成长度
    arrival = torch.sort(torch.randint(0, 96, (48,), generator=generator)).values  # 到达时刻并排序
    requests = [Request(index, int(arrival[index]), int(prompt[index]), int(generated[index])) for index in range(48)]  # 组装请求
    block_size = 16  # 每个物理块的 token 数
    num_blocks = 128  # 物理块总预算
    max_batch = 8  # 同时运行的请求数上限
    prefill_tokens_per_step = 64  # 每个 engine step 最多处理的 prompt token
    continuous = continuous_batching(requests, block_size, num_blocks, max_batch, prefill_tokens_per_step)  # 连续批处理
    static = static_batching(requests, block_size, num_blocks, max_batch, prefill_tokens_per_step)  # 静态批处理
    print("== 3. 连续批处理 vs 静态批处理 ==")  # 小节标题
    print(f"requests=48 block_size={block_size} num_blocks={num_blocks} max_batch={max_batch} prefill_per_step={prefill_tokens_per_step}")  # 实验配置
    header = f"{'policy':<20}{'finished':>9}{'steps':>7}{'throughput':>11}{'avg_ttft':>10}{'avg_latency':>12}{'peak_blocks':>13}"  # 表头
    print(header)  # 打印表头
    for result in (continuous, static):  # 依次打印两个方案
        print(f"{result.name:<20}{len(result.completions):>9}{result.total_steps:>7}{result.throughput:>11.3f}{result.avg_ttft:>10.2f}{result.avg_latency:>12.2f}{result.peak_blocks:>13}")  # 一行指标
    ty = continuous.throughput / static.throughput  # 吞吐提升倍数
    ttft_ratio = continuous.avg_ttft / static.avg_ttft  # TTFT 比例，越小越好
    print(f"throughput_ratio_continuous_over_static={ty:.2f} ttft_ratio={ttft_ratio:.2f}")  # 汇总对比


def experiment_visual_budget() -> None:  # 视觉 token、KV 显存与 prefill 计算量
    kv_config = CacheConfig(block_size=16, num_layers=32, num_kv_heads=8, head_dim=128)  # 一个 7B 级 GQA LLM 的 KV 形状
    text_tokens = 128  # 问题文本占用的 token
    kv_budget_gib = 8.0  # 假设 24GB 卡留给 KV 的预算
    model_params = 7.0e9  # 假设 LLM 有 7B 参数
    num_layers = 32  # 层数
    total_heads, head_dim = 32, 128  # 注意力总宽度为 4096
    configs = [  # 分辨率、patch 与空间合并配置
        ("Qwen2-VL 224", 224, 224, 14, 2),  # 低分辨率，视觉 token 少
        ("Qwen2-VL 448", 448, 448, 14, 2),  # 中分辨率
        ("Qwen2-VL 896", 896, 896, 14, 2),  # 高分辨率
        ("LLaVA-like 336", 336, 336, 14, 1),  # 不合并，token 较多
    ]  # 配置列表结束
    print("== 4. 视觉 token 预算、KV 显存与 prefill 计算量 ==")  # 小节标题
    print(f"text_tokens={text_tokens} kv_budget_GiB={kv_budget_gib} bytes_per_token={kv_config.bytes_per_token} model_params=7B")  # 假设
    print("note: 这是解析估算，不是 GPU 实测；max_images 按固定 KV 预算计算")  # 诚实标注
    baseline = None  # 相对计算量的基准
    for label, width, height, patch, merge in configs:  # 遍历每种图像配置
        visual = visual_token_count(width, height, patch, merge)  # 视觉 token 数
        total = visual + text_tokens  # 图文总 token
        kv_mib = total * kv_config.bytes_per_token / (1024 ** 2)  # 单请求 KV 显存 MiB
        concurrent = max_concurrent_images(visual, text_tokens, kv_config.bytes_per_token, kv_budget_gib)  # 预估并发图片数
        flops = prefill_flops(total, model_params, num_layers, total_heads, head_dim)  # prefill 计算量
        if baseline is None:  # 第一个配置作为基准
            baseline = flops  # 锁住基准
        relative = flops / baseline  # 相对基准的倍数
        print(f"{label:<15} {width}x{height} visual={visual:>4} total={total:>4} kv_MiB={kv_mib:>7.1f} max_images={concurrent:>3} prefill_GFLOPs={flops / 1e9:>9.1f} relative={relative:>4.2f}x")  # 一行指标


def main() -> None:  # 按顺序跑四组机制实验
    if hasattr(sys.stdout, "reconfigure"):  # 有些运行环境不支持 reconfigure
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows 默认 GBK 会把中文标题变成乱码
    torch.manual_seed(2023)  # 固定随机种子
    print(f"device=cpu torch={torch.__version__} seed=2023")  # 打印环境与种子
    experiment_paged_attention()  # 第一组：分页注意力等价性
    experiment_memory_waste()  # 第二组：分页 vs 连续分配
    experiment_scheduling()  # 第三组：连续 vs 静态批处理
    experiment_visual_budget()  # 第四组：视觉 token 预算


if __name__ == "__main__":  # 只有直接运行脚本才执行
    main()  # 开始实验
