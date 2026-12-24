"""训练 6 种位置编码的小型 LM：训练长度 64，测试长度 64/128/256（Tiny Shakespeare）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import sys  # 调整导入路径
import time  # 计时
from pathlib import Path  # 定位数据与同目录模块

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 优先导入同目录 core

import torch  # 张量与自动微分
import torch.nn.functional as F  # 交叉熵

from core import PositionLM, rope_unit_tests, total_params  # 导入本目录实现


def make_batch(data: torch.Tensor, block: int, batch: int, generator: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:  # 构造语言模型批
    """随机抽取 batch 段长度 block 的输入与右移目标。"""  # 函数说明
    starts = torch.randint(0, data.numel() - block - 1, (batch,), generator=generator)  # 随机起点
    x = torch.stack([data[s:s + block] for s in starts.tolist()])  # (B,T)
    y = torch.stack([data[s + 1:s + block + 1] for s in starts.tolist()])  # (B,T)
    return x.to(device), y.to(device)  # 移到设备


@torch.no_grad()  # 评估不需要梯度
def evaluate(model: PositionLM, data: torch.Tensor, block: int, device: torch.device, batch: int = 32, seed: int = 777) -> float:  # 固定验证 loss
    """在给定序列长度上计算固定验证批的平均交叉熵。"""  # 函数说明
    model.eval()  # 评估模式
    generator = torch.Generator().manual_seed(seed)  # 每个方法共用同一批验证窗口
    x, y = make_batch(data, block, batch, generator, device)  # 验证批
    logits, _ = model(x)  # (B,T,V)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # 平均 token loss
    model.train()  # 恢复训练
    return loss.item()  # 返回标量


@torch.no_grad()  # 统计注意力不需要梯度
def attention_stats(model: PositionLM, data: torch.Tensor, block: int, device: torch.device, batch: int = 4) -> tuple[float, float]:  # 注意力模式统计
    """在长度 block 上统计最后一层注意力的平均熵与平均回看距离。"""  # 函数说明
    model.eval()  # 评估模式
    generator = torch.Generator().manual_seed(321)  # 固定注意力批
    x, _ = make_batch(data, block, batch, generator, device)  # 输入批
    _, attns = model(x)  # attns 列表，每层 (B,H,T,T)
    probs = attns[-1][0]  # 第一样本最后一层 (H,T,T)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean()  # 注意力分布熵，越低越尖
    positions = torch.arange(block, device=device, dtype=probs.dtype)  # 位置下标
    expected = (probs * positions[None, None, :]).sum(-1)  # 每个 query 的期望关注位置
    distance = (positions[None, None, :] - expected).mean()  # 期望回看距离
    model.train()  # 恢复训练
    return float(entropy), float(distance)  # 返回熵与距离


def train_one(pos_type: str, vocab_size: int, train_ids: torch.Tensor, device: torch.device, train_len: int = 64, steps: int = 80, batch: int = 32) -> tuple[PositionLM, float, float]:  # 训练单个位置编码
    """固定初始化与数据顺序，训练一个位置编码变体。"""  # 函数说明
    torch.manual_seed(1234)  # 固定初始化
    model = PositionLM(  # 构造模型
        vocab_size=vocab_size,  # 字符词表大小
        pos_type=pos_type,  # 位置编码类型
        train_len=train_len,  # 可学习位置表与训练长度
    ).to(device)  # 移到设备
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)  # AdamW 优化器
    generator = torch.Generator().manual_seed(7)  # 固定数据顺序
    start = time.perf_counter()  # 开始计时
    model.train()  # 训练模式
    for step in range(steps):  # 训练循环
        x, y = make_batch(train_ids, train_len, batch, generator, device)  # 当前批
        logits, _ = model(x)  # (B,T,V)
        if step == 0 and pos_type == "sinusoidal":  # 只在第一种方法第一步打印
            print(f"lm x={tuple(x.shape)} y={tuple(y.shape)} logits={tuple(logits.shape)}")  # 打印关键形状
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))  # 平均 token loss
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
    elapsed = time.perf_counter() - start  # 训练耗时
    return model, loss.item(), elapsed  # 返回模型、最后一步 loss 与耗时


def main() -> None:  # 主实验
    """先做 RoPE 单元测试，再训练并评测六种位置编码。"""  # 函数说明
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device} seed=0")  # 打印设备
    tests = rope_unit_tests(device)  # 运行 RoPE 单元测试
    print(f"rope_unit_tests={tests}")  # 打印测试结果

    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    text = (root / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")  # 读取文本
    chars = sorted(set(text))  # 字符词表
    stoi = {ch: index for index, ch in enumerate(chars)}  # 字符到下标
    ids = torch.tensor([stoi[ch] for ch in text[:60000]], dtype=torch.long)  # 前 60000 字符
    train_ids = ids[:40000]  # 训练段
    eval_ids = ids[40000:]  # 评测段
    print(f"vocab={len(chars)} train_len=64 train_ids={tuple(train_ids.shape)} eval_ids={tuple(eval_ids.shape)} steps=80 batch=32")  # 打印训练设置

    pos_types = ["sinusoidal", "learned", "relative", "rope", "alibi", "nope"]  # 六种位置编码
    for pos_type in pos_types:  # 逐个训练评测
        model, train_loss, elapsed = train_one(pos_type, len(chars), train_ids, device)  # 训练
        loss64 = evaluate(model, eval_ids, 64, device)  # 同长度
        loss128 = evaluate(model, eval_ids, 128, device)  # 2 倍长度
        loss256 = evaluate(model, eval_ids, 256, device, batch=16)  # 4 倍长度
        entropy, distance = attention_stats(model, eval_ids, 128, device)  # 长度 128 注意力模式
        print(  # 打印一行结果
            f"pos={pos_type:10s} params={total_params(model)} train={train_loss:.4f} "  # 训练 loss 与参数量
            f"L64={loss64:.4f} L128={loss128:.4f} L256={loss256:.4f} "  # 三个长度的验证 loss
            f"entropy128={entropy:.3f} attn_dist128={distance:.2f} sec={elapsed:.2f}"  # 注意力模式与耗时
        )  # 结束打印
    print("note: learned 位置表只覆盖 0..63，超出位置填零；其余方法结构外推。")  # 诚实说明


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
