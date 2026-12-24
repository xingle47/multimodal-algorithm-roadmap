"""训练字符级小 LM，对比 LayerNorm+ReLU、RMSNorm+ReLU、RMSNorm+SwiGLU（Tiny Shakespeare）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import sys  # 调整导入路径
import time  # 计时
from pathlib import Path  # 定位本目录与数据文件

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 优先导入同目录 core

import torch  # 张量与自动微分
import torch.nn.functional as F  # 交叉熵

from core import (  # 导入本目录实现
    RMSNorm,  # 均方根归一化
    TinyLM,  # 小型语言模型
    bpe_decode,  # BPE 解码
    bpe_encode,  # BPE 编码
    bpe_train,  # BPE 合并训练
    generate,  # 自回归生成
    sampling_probs,  # 解码过滤
    total_params,  # 参数量统计
)  # 结束导入


def make_batch(data: torch.Tensor, block: int, batch: int, generator: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:  # 构造语言模型批
    """随机抽取 batch 段长度 block 的输入与右移一位的目标。"""  # 函数说明
    starts = torch.randint(0, data.numel() - block - 1, (batch,), generator=generator)  # 随机起点
    x = torch.stack([data[s:s + block] for s in starts.tolist()])  # (B,T)
    y = torch.stack([data[s + 1:s + block + 1] for s in starts.tolist()])  # (B,T) 目标右移一位
    return x.to(device), y.to(device)  # 移到设备


@torch.no_grad()  # 评估不需要梯度
def evaluate(model: TinyLM, data: torch.Tensor, block: int, batch: int, device: torch.device) -> float:  # 固定批验证 loss
    """在固定验证批上计算平均交叉熵。"""  # 函数说明
    model.eval()  # 评估模式
    generator = torch.Generator().manual_seed(999)  # 固定验证批
    x, y = make_batch(data, block, batch, generator, device)  # 固定验证数据
    logits, _ = model(x)  # (B,T,V)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # 平均 token loss
    model.train()  # 恢复训练模式
    return loss.item()  # 返回标量


def train_variant(name: str, ffn_type: str, ffn_hidden: int, norm_type: str, train_ids: torch.Tensor, val_ids: torch.Tensor, vocab_size: int, device: torch.device, steps: int = 80, batch: int = 24, block: int = 48) -> tuple[TinyLM, float, list[float], float, float, int]:  # 训练单个变体
    """固定初始化与数据顺序地训练一个模型变体。"""  # 函数说明
    torch.manual_seed(1234)  # 固定模型初始化
    model = TinyLM(  # 构造小型语言模型
        vocab_size=vocab_size,  # 字符词表大小
        dim=176,  # 隐藏维度
        n_layers=4,  # Transformer 层数
        n_heads=4,  # 注意力头数
        ffn_hidden=ffn_hidden,  # FFN 隐层宽度
        ffn_type=ffn_type,  # relu 或 swiglu
        norm_type=norm_type,  # ln 或 rms
    ).to(device)  # 放到设备
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)  # AdamW 优化器
    generator = torch.Generator().manual_seed(7)  # 固定数据顺序
    history: list[float] = []  # 记录训练 loss
    start = time.perf_counter()  # 开始计时
    model.train()  # 训练模式
    for step in range(steps):  # 训练循环
        x, y = make_batch(train_ids, block, batch, generator, device)  # 当前批
        logits, _ = model(x)  # (B,T,V)
        if step == 0 and name == "LN+ReLU":  # 只在基线第一步打印一次
            print(f"lm x={tuple(x.shape)} y={tuple(y.shape)} logits={tuple(logits.shape)}")  # 打印关键形状
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # 平均 token loss
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        history.append(loss.item())  # 记录 loss
    elapsed = time.perf_counter() - start  # 训练耗时
    val_loss = evaluate(model, val_ids, block, 32, device)  # 固定验证 loss
    return model, history[-1], history, val_loss, elapsed, total_params(model)  # 返回结果


def main() -> None:  # 主实验
    """串联 BPE、归一化统计、解码过滤与三个 LM 变体的训练对比。"""  # 函数说明
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device} seed=0")  # 打印设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    text = (root / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")  # 读取 Tiny Shakespeare

    merges, vocab = bpe_train(text[:12000], 200)  # 从零训练 BPE 合并表
    sample_text = text[:2000]  # 演示切片
    tokens = bpe_encode(sample_text, merges)  # 用合并表编码
    roundtrip = bpe_decode(tokens, merges) == sample_text  # 检查无损还原
    print(f"bpe merges={len(merges)} vocab={len(vocab)} first_merges={merges[:4]}")  # 打印 BPE 统计
    print(f"bpe chars={len(sample_text)} tokens={len(tokens)} ratio={len(tokens) / len(sample_text):.3f} roundtrip={roundtrip}")  # 打印压缩率

    chars = sorted(set(text[:30000]))  # 字符级词表
    stoi = {ch: index for index, ch in enumerate(chars)}  # 字符到下标
    ids = torch.tensor([stoi[ch] for ch in text[:30000]], dtype=torch.long)  # 字符编码序列
    train_ids = ids[:24000]  # 训练段
    val_ids = ids[24000:]  # 验证段
    print(f"vocab_size={len(chars)} train_ids={tuple(train_ids.shape)} val_ids={tuple(val_ids.shape)}")  # 打印数据形状

    probe = torch.randn(2, 8, 16)  # 归一化探针输入
    rms_out = RMSNorm(16)(probe)  # RMSNorm 输出
    layer_out = torch.nn.LayerNorm(16)(probe)  # LayerNorm 输出
    print(f"norm probe shape_in={tuple(probe.shape)} rms_shape={tuple(rms_out.shape)} rms_token_mean={rms_out.mean(-1)[0, 0].item():.4f} ln_token_mean={layer_out.mean(-1)[0, 0].item():.4f}")  # 对比是否中心化

    logits = torch.tensor([3.0, 2.0, 1.0, 0.5, 0.0, -1.0, -2.0])  # 固定演示 logits
    settings = [  # 解码设置
        ("T=1.0", 1.0, 0, 1.0),  # 基础采样
        ("T=0.5", 0.5, 0, 1.0),  # 低温更尖
        ("T=2.0", 2.0, 0, 1.0),  # 高温更平
        ("top_k=3", 1.0, 3, 1.0),  # 只留 3 个候选
        ("top_p=0.9", 1.0, 0, 0.9),  # 核采样
    ]  # 结束设置
    for label, temperature, top_k, top_p in settings:  # 逐个设置
        probs = sampling_probs(logits, temperature, top_k, top_p)  # 过滤后的分布
        entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum())  # 分布熵
        support = int((probs > 0).sum())  # 非零候选数
        print(f"sampling {label}: top1={float(probs.max()):.3f} entropy={entropy:.3f} support={support}")  # 打印统计

    variants = [  # 三个消融变体
        ("LN+ReLU", "relu", 384, "ln"),  # 基线：LayerNorm + 基础 FFN
        ("LN+SwiGLU", "swiglu", 256, "ln"),  # 只换 FFN，参数与 384 宽 ReLU 对齐
        ("RMS+SwiGLU", "swiglu", 256, "rms"),  # 再把 LayerNorm 换成 RMSNorm
    ]  # 结束变体
    models: dict[str, TinyLM] = {}  # 保存训练后的模型
    for name, ffn_type, ffn_hidden, norm_type in variants:  # 逐变体训练
        model, last_loss, history, val_loss, elapsed, params = train_variant(name, ffn_type, ffn_hidden, norm_type, train_ids, val_ids, len(chars), device)  # 训练
        models[name] = model  # 保存模型
        print(f"variant={name} params={params} loss_start={history[0]:.4f} loss_end={last_loss:.4f} val={val_loss:.4f} sec={elapsed:.2f}")  # 打印结果

    model = models["RMS+SwiGLU"]  # 用最后一个变体生成
    prompt = "ROMEO: "  # 生成提示
    idx = torch.tensor([[stoi[ch] for ch in prompt]], device=device)  # (1,T)
    generator = torch.Generator(device=device).manual_seed(42)  # 固定生成随机数
    out = generate(model, idx, 60, temperature=0.8, top_k=20, generator=generator)  # 生成 60 个 token
    generated = "".join(chars[i] for i in out[0].tolist())  # 解码成字符
    print(f"generated_tokens=60: {generated!r}")  # 打印生成文本


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
