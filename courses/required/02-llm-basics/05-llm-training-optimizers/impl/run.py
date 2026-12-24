"""训练小型 LM，对比手写 SGD-Momentum/Adam/AdamW/Adafactor 与训练工程消融。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import math  # cosine 学习率
import sys  # 调整导入路径
import time  # 计时
from pathlib import Path  # 定位数据与同目录模块

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 优先导入同目录 core

import torch  # 张量与自动微分
import torch.nn.functional as F  # 交叉熵

from core import (  # 导入本目录实现
    Adafactor,  # 分解二阶矩优化器
    Adam,  # 耦合 L2 的 Adam
    AdamW,  # 解耦权重衰减的 Adam
    CausalLM,  # 小型语言模型
    SGDMomentum,  # 带动量的 SGD
    optimizer_state_bytes,  # 优化器状态字节估算
    total_params,  # 参数量统计
)  # 结束导入


def make_batch(data: torch.Tensor, block: int, batch: int, generator: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:  # 构造语言模型批
    """随机抽取 batch 段长度 block 的输入与右移目标。"""  # 函数说明
    starts = torch.randint(0, data.numel() - block - 1, (batch,), generator=generator)  # 随机起点
    x = torch.stack([data[s:s + block] for s in starts.tolist()])  # (B,T)
    y = torch.stack([data[s + 1:s + block + 1] for s in starts.tolist()])  # (B,T)
    return x.to(device), y.to(device)  # 移到设备


@torch.no_grad()  # 评估不需要梯度
def evaluate(model: CausalLM, data: torch.Tensor, block: int, device: torch.device, batch: int = 32, seed: int = 999) -> float:  # 固定验证 loss
    """在固定验证批上计算平均交叉熵。"""  # 函数说明
    model.eval()  # 评估模式
    generator = torch.Generator().manual_seed(seed)  # 固定验证批
    x, y = make_batch(data, block, batch, generator, device)  # 验证数据
    logits = model(x)  # (B,T,V)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # 平均 token loss
    model.train()  # 恢复训练
    return loss.item()  # 返回标量


def lr_at(step: int, base_lr: float, total_steps: int, warmup: int = 10) -> float:  # 学习率日程
    """线性 warmup 后 cosine 衰减到 base_lr 的 10%。"""  # 函数说明
    if step < warmup:  # warmup 阶段
        return base_lr * (step + 1) / warmup  # 线性升温
    progress = (step - warmup) / max(1, total_steps - warmup)  # 剩余进度 0..1
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))  # 从 1 衰减到 0
    return base_lr * (0.1 + 0.9 * cosine)  # 衰减到 10%


def build_optimizer(name: str, model: CausalLM, lr: float, weight_decay: float):  # 构造手写优化器
    """按名字返回本目录实现的手写优化器。"""  # 函数说明
    if name == "sgd":  # SGD + 动量
        return SGDMomentum(model.parameters(), lr=lr, momentum=0.9)  # 动量 0.9
    if name == "adam":  # Adam（L2 耦合）
        return Adam(model.parameters(), lr=lr, weight_decay=weight_decay)  # 耦合权重衰减
    if name == "adamw":  # AdamW
        return AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)  # 解耦权重衰减
    if name == "adafactor":  # Adafactor
        return Adafactor(model.parameters(), lr=lr, weight_decay=weight_decay)  # 分解二阶矩
    raise ValueError(name)  # 未知优化器报错


def run_one(  # 训练并评估一组配置
    label: str,  # 打印用名称
    opt_name: str,  # 优化器名称
    lr: float,  # 基础学习率
    weight_decay: float,  # 权重衰减
    device: torch.device,  # 运行设备
    train_ids: torch.Tensor,  # 训练数据
    val_ids: torch.Tensor,  # 验证数据
    vocab_size: int,  # 词表大小
    schedule: bool = False,  # 是否启用 warmup+cosine
    clip: float = 0.0,  # 梯度裁剪阈值，0 表示不裁剪
    amp: bool = False,  # 是否使用 bf16 autocast
    steps: int = 80,  # 训练步数
    block: int = 32,  # 序列长度
    batch: int = 32,  # batch 大小
) -> tuple[float, float, float, int]:  # 返回 train/val loss、耗时与状态字节
    """固定初始化、数据顺序与步数，跑完一种配置。"""  # 函数说明
    torch.manual_seed(1234)  # 固定模型初始化
    model = CausalLM(vocab_size=vocab_size, max_len=block).to(device)  # 小型语言模型
    optimizer = build_optimizer(opt_name, model, lr, weight_decay)  # 手写优化器
    generator = torch.Generator().manual_seed(7)  # 固定数据顺序
    start = time.perf_counter()  # 开始计时
    model.train()  # 训练模式
    for step in range(steps):  # 训练循环
        if schedule:  # 启用日程时
            optimizer.lr = lr_at(step, lr, steps)  # 每个 warmup/decay 步覆盖学习率
        x, y = make_batch(train_ids, block, batch, generator, device)  # 当前批
        optimizer.zero_grad()  # 清空梯度
        if amp:  # 混合精度分支
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):  # bf16 前向
                logits = model(x)  # (B,T,V)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # 训练 loss
        else:  # 全精度分支
            logits = model(x)  # (B,T,V)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # 训练 loss
        loss.backward()  # 反向传播
        if clip > 0.0:  # 启用梯度裁剪时
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)  # 按全局范数裁剪
        optimizer.step()  # 手写更新
    elapsed = time.perf_counter() - start  # 训练耗时
    train_loss = loss.item()  # 最后一个训练批的 loss
    val_loss = evaluate(model, val_ids, block, device, batch=batch)  # 固定验证 loss
    state_bytes = optimizer_state_bytes(opt_name, model)  # 理论优化器状态字节
    return train_loss, val_loss, elapsed, state_bytes  # 返回结果


def main() -> None:  # 主实验
    """先比四种优化器，再做 AdamW 的日程/裁剪/权重衰减/AMP 消融。"""  # 函数说明
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device} seed=1234 steps=80 batch=32 block=32")  # 打印设置
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    text = (root / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")  # 读取文本
    chars = sorted(set(text))  # 字符词表
    stoi = {ch: index for index, ch in enumerate(chars)}  # 字符到下标
    ids = torch.tensor([stoi[ch] for ch in text[:30000]], dtype=torch.long)  # 编码前 30000 字符
    train_ids = ids[:24000]  # 训练段
    val_ids = ids[24000:]  # 验证段

    torch.manual_seed(1234)  # 探针模型固定初始化
    probe = CausalLM(vocab_size=len(chars), max_len=32).to(device)  # 探针模型
    generator = torch.Generator().manual_seed(7)  # 固定探针数据
    probe_x, probe_y = make_batch(train_ids, 32, 32, generator, device)  # 探针批
    probe_logits = probe(probe_x)  # (B,T,V)
    init_val = evaluate(probe, val_ids, 32, device)  # 初始验证 loss
    print(f"params={total_params(probe)} x={tuple(probe_x.shape)} y={tuple(probe_y.shape)} logits={tuple(probe_logits.shape)} init_val={init_val:.4f}")  # 打印形状与初始 loss
    print("optimizer comparison (lr: sgd=0.05, adam/adamw/adafactor=2e-3; state_mem 为理论优化器状态):")  # 小标题
    comparisons = [  # 第一组：优化器对比
        ("sgd-momentum", "sgd", 0.05, 0.1),  # SGD-M
        ("adam-l2", "adam", 2e-3, 0.1),  # Adam 耦合 L2
        ("adamw", "adamw", 2e-3, 0.1),  # AdamW 解耦权重衰减
        ("adafactor", "adafactor", 2e-3, 0.1),  # Adafactor
    ]  # 结束第一组
    for label, opt_name, lr, weight_decay in comparisons:  # 逐个优化器
        train_loss, val_loss, elapsed, state_bytes = run_one(label, opt_name, lr, weight_decay, device, train_ids, val_ids, len(chars))  # 训练
        print(f"{label:14s} train={train_loss:.4f} val={val_loss:.4f} sec={elapsed:.2f} state_mem={state_bytes / 1024:.1f}KB")  # 打印结果

    print("adamw ablations (baseline = adamw wd=0.1 constant above):")  # 第二组标题
    ablations = [  # 每次只改一个因素
        ("no-weight-decay", 0.0, False, 0.0, False),  # 去掉权重衰减
        ("warmup+cosine", 0.1, True, 0.0, False),  # 加入 warmup 与 cosine
        ("clip=1.0", 0.1, False, 1.0, False),  # 加入梯度裁剪
        ("amp-bf16", 0.1, False, 0.0, True),  # 混合精度
    ]  # 结束第二组
    for label, weight_decay, schedule, clip, amp in ablations:  # 逐个消融
        train_loss, val_loss, elapsed, state_bytes = run_one(label, "adamw", 2e-3, weight_decay, device, train_ids, val_ids, len(chars), schedule=schedule, clip=clip, amp=amp)  # 训练
        print(f"{label:14s} train={train_loss:.4f} val={val_loss:.4f} sec={elapsed:.2f} state_mem={state_bytes / 1024:.1f}KB")  # 打印结果
    print("note: 所有结果来自 80 步 toy 训练，只用于机制对照，不代表论文结论。")  # 诚实说明


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
