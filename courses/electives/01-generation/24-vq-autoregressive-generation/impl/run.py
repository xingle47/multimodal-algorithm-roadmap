"""训练小 VQ 自编码器并做离散 code 自回归实验（CIFAR-10 子集缩到 16x16）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import math  # exp 计算 perplexity
import sys  # 调整模块搜索路径
import time  # 计时
from pathlib import Path  # 路径处理

import torch  # 导入 PyTorch
import torch.nn.functional as F  # 函数式接口

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从同目录导入 core
from core import (  # 导入本目录实现
    CodeLM,  # 自回归 code 模型
    VQAutoEncoder,  # VQ 自编码器
    bigram_baseline,  # bigram 基线
    codebook_stats,  # 码本统计
    encode_codes,  # 编码为 code 序列
    load_cifar_tiny,  # 读取本地数据
    nearest_code,  # 最近邻量化
    total_params,  # 参数量
)  # 结束导入

NUM_CODES = 64  # 码本大小
CODE_DIM = 64  # 码向量维度
BATCH_SIZE = 64  # batch 大小
VQ_STEPS = 200  # 每个 VQ 配置的训练步数
AR_STEPS = 400  # code 自回归训练步数
SEED = 0  # 固定随机种子
TRAIN_SIZE = 1800  # 训练集图像数


def train_vq(images_train: torch.Tensor, images_val: torch.Tensor, use_ema: bool, reset_dead: bool, device: torch.device) -> tuple[VQAutoEncoder, float, float, dict[str, float], float]:  # 训练一个配置
    """训练 VQ 自编码器，返回模型、验证重建 MSE、最差样本、码本统计和训练 loss。"""  # 函数说明
    torch.manual_seed(SEED)  # 每个配置使用相同初始化
    model = VQAutoEncoder(num_codes=NUM_CODES, code_dim=CODE_DIM, use_ema=use_ema, reset_dead=reset_dead).to(device)  # 构建模型
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # Adam 优化器
    model.train()  # 训练模式
    losses = []  # 记录重建损失
    for _ in range(VQ_STEPS):  # 训练循环
        index = torch.randint(0, images_train.size(0), (BATCH_SIZE,), device=device)  # 随机 batch 索引
        batch = images_train[index]  # (B,3,16,16)
        output = model(batch)  # 编码-量化-解码
        recon_loss = F.mse_loss(output["recon"], batch)  # 重建 MSE
        loss = recon_loss + output["vq_loss"]  # 总损失 = 重建 + 量化
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        losses.append(recon_loss.item())  # 记录
    model.eval()  # 评估模式
    with torch.no_grad():  # 评估不需要梯度
        output = model(images_val)  # 整个验证集前向
        recon_mse = F.mse_loss(output["recon"], images_val).item()  # 验证重建 MSE
        per_sample = (output["recon"] - images_val).flatten(1).pow(2).mean(dim=1)  # 每个样本 MSE
        worst = per_sample.max().item()  # 最差样本 MSE
        stats = codebook_stats(output["indices"], NUM_CODES)  # 码本统计
    return model, recon_mse, worst, stats, sum(losses[-20:]) / 20.0  # 返回训练结果


def main() -> None:  # 主实验
    torch.manual_seed(SEED)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device} seed={SEED}")  # 打印设备与种子
    images, _ = load_cifar_tiny()  # 读取小图数据
    images = F.avg_pool2d(images, kernel_size=2)  # 32x32 -> 16x16，加速 toy 训练
    images_train = images[:TRAIN_SIZE].to(device)  # 训练划分
    images_val = images[TRAIN_SIZE:].to(device)  # 验证划分
    print(f"images={tuple(images.shape)} train={tuple(images_train.shape)} val={tuple(images_val.shape)}")  # 数据形状
    configs = [("grad", False, False), ("ema", True, False), ("ema+reset", True, True)]  # 三种码本更新对照
    models = {}  # 保存各配置模型
    for name, use_ema, reset_dead in configs:  # 逐配置训练
        start = time.perf_counter()  # 开始计时
        model, recon_mse, worst, stats, train_mse = train_vq(images_train, images_val, use_ema, reset_dead, device)  # 训练
        elapsed = time.perf_counter() - start  # 训练耗时
        models[name] = model  # 保存模型
        print(  # 打印一行指标
            f"vq cfg={name} train_mse={train_mse:.5f} recon_mse={recon_mse:.5f} worst_mse={worst:.5f} "  # 重建指标
            f"used={stats['num_used']}/{NUM_CODES} dead={NUM_CODES - stats['num_used']} usage={stats['usage_rate']:.3f} ppl={stats['perplexity']:.2f} "  # 码本指标
            f"resets={model.quantizer.dead_resets} time={elapsed:.2f}s"  # 重置数与耗时
        )  # 结束打印
    best = models["ema+reset"]  # 用 EMA+死码重置结果做生成器
    sample = images_val[:8]  # 取 8 张做形状检查
    with torch.no_grad():  # 只做形状检查
        z = best.encoder(sample)  # (8,64,4,4)
        indices, dist = nearest_code(z, best.quantizer.codebook)  # 距离与最近邻
        recon = best.decoder(best.quantizer(z)[0])  # 重建
    print(f"shapes: image={tuple(sample.shape)} z={tuple(z.shape)} dist={tuple(dist.shape)} index={tuple(indices.shape)} recon={tuple(recon.shape)}")  # 关键形状
    print(f"vq params={total_params(best)} codebook={NUM_CODES}x{CODE_DIM}")  # 参数量
    codes = encode_codes(best, images.to(device))  # 全部图像 -> code 序列 (N,16)
    train_codes = codes[:TRAIN_SIZE]  # 训练序列
    val_codes = codes[TRAIN_SIZE:]  # 验证序列
    print(f"ar codes={tuple(codes.shape)} train={tuple(train_codes.shape)} val={tuple(val_codes.shape)}")  # 序列形状
    torch.manual_seed(SEED)  # 固定 AR 初始化
    lm = CodeLM(num_codes=NUM_CODES, seq_len=codes.size(1), dim=64, layers=2, heads=4).to(device)  # 自回归模型
    optimizer = torch.optim.Adam(lm.parameters(), lr=1e-3)  # AR 优化器
    lm.train()  # 训练模式
    ar_losses = []  # 记录 AR 损失
    for _ in range(AR_STEPS):  # AR 训练循环
        index = torch.randint(0, train_codes.size(0), (BATCH_SIZE,), device=device)  # 随机序列 batch
        seq = train_codes[index]  # (B,16)
        logits = lm(seq[:, :-1])  # 用前 15 个预测后 15 个
        loss = F.cross_entropy(logits.reshape(-1, NUM_CODES), seq[:, 1:].reshape(-1))  # 下一 code 交叉熵
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        ar_losses.append(loss.item())  # 记录
    lm.eval()  # 评估模式
    with torch.no_grad():  # 验证不需要梯度
        logits = lm(val_codes[:, :-1])  # 验证 logits
        targets = val_codes[:, 1:]  # 验证目标
        val_loss = F.cross_entropy(logits.reshape(-1, NUM_CODES), targets.reshape(-1)).item()  # 验证 loss
        accuracy = (logits.argmax(dim=-1) == targets).float().mean().item()  # 验证精度
    print(f"ar transformer train_loss={sum(ar_losses[-20:]) / 20:.4f} val_loss={val_loss:.4f} ppl={math.exp(val_loss):.2f} acc={accuracy:.3f} params={total_params(lm)}")  # AR 指标
    bigram_acc, bigram_nll = bigram_baseline(train_codes.cpu(), val_codes.cpu(), NUM_CODES)  # bigram 基线
    print(f"ar bigram val_loss={bigram_nll:.4f} ppl={math.exp(bigram_nll):.2f} acc={bigram_acc:.3f}")  # 基线对比


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
