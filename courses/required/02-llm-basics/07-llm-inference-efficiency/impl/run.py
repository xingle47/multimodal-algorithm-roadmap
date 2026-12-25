"""比较 MHA/MQA/GQA 的增量 KV cache 正确性、显存与解码耗时（随机权重 toy）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改导入路径
import time  # 计时
from pathlib import Path  # 定位本目录
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 计算 logits MSE
from torch import nn  # 线性层类型判断

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 导入同目录 core
from core import (  # 本目录实现
    GPTConfig,  # 配置
    TinyGPT,  # 小 decoder
    count_parameters,  # 参数量
    fake_quantize_model,  # 伪量化
    incremental_logits,  # 逐 token 解码
    kv_cache_bytes,  # KV cache 公式
    measured_cache_bytes,  # 实测 cache 字节
)  # 结束导入


@torch.no_grad()  # 推理不记录梯度
def benchmark_decode(  # 测量 decode 每 token 延迟
    model: TinyGPT,  # 模型
    batch: int,  # 批大小
    device: torch.device,  # 设备
    prefill_len: int = 256,  # 提示长度
    decode_steps: int = 32,  # 解码步数
    repeats: int = 2,  # 重复次数
) -> tuple[float, float]:  # 返回 (prefill_ms, decode_ms_per_token)
    prompts = torch.randint(0, model.cfg.vocab_size, (batch, prefill_len), device=device)  # 随机提示
    best_prefill = float("inf")  # 记录最快 prefill
    best_decode = float("inf")  # 记录最快解码
    for _ in range(repeats):  # 重复取最小值
        start = time.perf_counter()  # 开始 prefill
        logits, caches = model(prompts)  # 一次处理整段
        prefill_ms = (time.perf_counter() - start) * 1000.0  # prefill 毫秒
        best_prefill = min(best_prefill, prefill_ms)  # 记录更快的一次
        token = logits[:, -1].argmax(dim=-1, keepdim=True)  # 贪心取下一个 token
        start = time.perf_counter()  # 开始 decode
        for step in range(decode_steps):  # 逐 token 解码
            logits, caches = model(token, caches, start_pos=prefill_len + step)  # 只算一个 token
            token = logits[:, -1].argmax(dim=-1, keepdim=True)  # 贪心选 token
        per_token = (time.perf_counter() - start) * 1000.0 / decode_steps  # 每 token 毫秒
        best_decode = min(best_decode, per_token)  # 取最快
    return best_prefill, best_decode  # 返回两段耗时


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device} note=random_weights_toy_no_training")  # 打印设备与说明
    variants = [("MHA", 4), ("MQA", 1), ("GQA", 2)]  # 三种 KV 头配置
    models = {}  # 保存已建模型
    configs = {}  # 保存配置
    for name, n_kv_heads in variants:  # 逐配置
        cfg = GPTConfig(n_kv_heads=n_kv_heads)  # 构造配置
        model = TinyGPT(cfg).to(device).eval()  # 随机权重模型
        models[name] = model  # 保存模型
        configs[name] = cfg  # 保存配置
        tokens = torch.randint(0, cfg.vocab_size, (1, 16), device=device)  # 随机输入 (1,16)
        full_logits, caches = model(tokens)  # 整段前向
        incremental = incremental_logits(model, tokens)  # 逐 token 增量前向
        max_diff = (full_logits - incremental).abs().max().item()  # 最大数值差
        k_shape = tuple(caches[0][0].shape)  # 首层 K 形状 (B,Hkv,T,D)
        q_shape = (1, cfg.n_heads, 16, cfg.d_model // cfg.n_heads)  # query 头形状
        print(  # 打印形状与一致性
            f"{name}: kv_heads={n_kv_heads} params={count_parameters(model)} "  # 名称/头数/参数量
            f"q={q_shape} kv={k_shape} max_diff={max_diff:.2e}"  # query/KV 形状与误差
        )  # 结束打印
        assert max_diff < 1e-3  # 增量解码应与整段一致

    print("kv_cache_formula: batch=1 fp16, seq scaling")  # 显存公式标题
    toy_layers = configs["MHA"].n_layers  # 玩具层数
    toy_head_dim = configs["MHA"].d_model // configs["MHA"].n_heads  # 玩具每头维度
    for seq_len in (256, 512, 1024, 2048, 4096):  # 序列长度
        toy_bytes = kv_cache_bytes(toy_layers, 4, toy_head_dim, 1, seq_len)  # 玩具配置缓存
        example_bytes = kv_cache_bytes(32, 8, 128, 1, seq_len)  # 32 层 8 KV 头示例
        print(f"  seq={seq_len:5d} toy_kv={toy_bytes / 1024:.1f}KB example_32L_kv={example_bytes / 2**20:.1f}MB")  # 打印

    prompt = torch.randint(0, configs["MHA"].vocab_size, (1, 512), device=device)  # 512 token 提示
    _, caches = models["MHA"](prompt)  # 得到 MHA cache
    measured_mha = measured_cache_bytes(caches)  # 实测 fp32 字节数
    formula_mha = kv_cache_bytes(toy_layers, 4, toy_head_dim, 1, 512, dtype_bytes=4)  # 公式 fp32 字节数
    print(f"measured_mha_seq512={measured_mha}B formula={formula_mha}B equal={measured_mha == formula_mha}")  # 对比实测与公式

    for name, _ in variants:  # 每种结构
        for batch in (1, 4):  # 两种 batch
            prefill_ms, per_token_ms = benchmark_decode(models[name], batch, device)  # 计时
            print(f"decode {name} batch={batch} prefill_ms={prefill_ms:.2f} per_token_ms={per_token_ms:.3f}")  # 打印耗时

    base = models["MHA"]  # 以 MHA 为例
    qmodel = fake_quantize_model(base)  # 伪量化模型
    eval_tokens = torch.randint(0, configs["MHA"].vocab_size, (4, 32), device=device)  # 评估输入
    with torch.no_grad():  # 不记录梯度
        reference = base(eval_tokens)[0]  # 原模型 logits
        quantized = qmodel(eval_tokens)[0]  # 伪量化 logits
    mse = F.mse_loss(quantized, reference).item()  # logits MSE
    max_abs = (quantized - reference).abs().max().item()  # 最大绝对误差
    linear_modules = [m for m in base.modules() if isinstance(m, nn.Linear)]  # 所有线性层
    linear_params = sum(m.weight.numel() for m in linear_modules)  # 线性层权重元素数
    linear_outputs = sum(m.weight.shape[0] for m in linear_modules)  # 输出通道数（scale 数）
    int8_bytes = linear_params + linear_outputs * 4  # int8 权重 + fp32 scale
    fp32_bytes = linear_params * 4  # fp32 权重
    print(  # 打印量化误差与权重字节估算
        f"fake_quant_int8: logit_mse={mse:.2e} max_abs={max_abs:.2e} "  # 输出误差
        f"weight_bytes fp32={fp32_bytes} int8_scale={int8_bytes}"  # 权重内存对比
    )  # 结束打印


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
