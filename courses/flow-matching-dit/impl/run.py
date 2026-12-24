"""训练 2D flow matching MLP，比较 Euler/Heun、步数与时间采样，并做 DiT 形状/梯度检查。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import sys  # 调整模块搜索路径
import time  # 计时
from pathlib import Path  # 路径处理

import torch  # 导入 PyTorch
import torch.nn.functional as F  # 函数式接口

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从同目录导入 core
from core import (  # 导入本目录实现
    TinyDiT,  # 极简 DiT
    VelocityMLP,  # 2D 速度网络
    flow_matching_loss,  # CFM 损失
    flow_metrics,  # 采样指标
    make_two_moons,  # 合成数据
    sample_euler,  # Euler 采样
    sample_heun,  # Heun 采样
    total_params,  # 参数量
)  # 结束导入

SEED = 0  # 固定随机种子
TRAIN_STEPS = 1200  # 训练步数
BATCH_SIZE = 256  # batch 大小
EVAL_SAMPLES = 2048  # 采样评估数


def train_flow(data: torch.Tensor, time_mode: str, device: torch.device) -> tuple[VelocityMLP, float, float]:  # 训练一个时间采样配置
    """训练 VelocityMLP，返回模型、最后 100 步平均损失和耗时。"""  # 函数说明
    torch.manual_seed(SEED)  # 固定初始化与采样序列
    model = VelocityMLP(hidden=128, time_dim=32).to(device)  # 速度网络
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # Adam 优化器
    losses = []  # 记录损失
    start = time.perf_counter()  # 开始计时
    for _ in range(TRAIN_STEPS):  # 训练循环
        index = torch.randint(0, data.size(0), (BATCH_SIZE,), device=device)  # 随机 batch
        loss = flow_matching_loss(model, data[index], time_mode)  # CFM 损失
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        losses.append(loss.item())  # 记录
    elapsed = time.perf_counter() - start  # 训练耗时
    return model, sum(losses[-100:]) / 100.0, elapsed  # 返回模型与损失


def evaluate(name: str, model: VelocityMLP, data: torch.Tensor, device: torch.device) -> None:  # 评估一个模型
    """固定初始噪声，比较 Euler/Heun 与 1/10/50 步的采样质量。"""  # 函数说明
    generator = torch.Generator(device=device).manual_seed(1234)  # 固定初始噪声
    x0 = torch.randn(EVAL_SAMPLES, 2, generator=generator, device=device)  # (N,2)
    for sampler_name, sampler in (("euler", sample_euler), ("heun", sample_heun)):  # 两种采样器
        for steps in (1, 10, 50):  # 三种步数
            start = time.perf_counter()  # 开始计时
            samples = sampler(model, x0.clone(), steps)  # 从同一噪声采样
            elapsed = time.perf_counter() - start  # 采样耗时
            metrics = flow_metrics(samples.cpu(), data.cpu())  # 质量代理指标
            print(f"{name} {sampler_name} steps={steps:02d} nn_dist={metrics['nn_dist']:.3f} near={metrics['near_frac']:.3f} time={elapsed:.3f}s")  # 打印指标


def dit_check(device: torch.device) -> None:  # DiT 形状与梯度检查
    """验证 patchify、adaLN-Zero 初始门控以及梯度是否按预期打开。"""  # 函数说明
    torch.manual_seed(SEED)  # 固定初始化
    model = TinyDiT(image_size=16, patch_size=4, in_channels=3, dim=48, depth=2, heads=4).to(device)  # 极简 DiT
    images = torch.randn(4, 3, 16, 16, device=device, requires_grad=True)  # 随机输入并记录梯度
    target = torch.randn_like(images)  # 速度回归目标
    t = torch.rand(4, device=device)  # 随机时间条件
    tokens = model.patch_embed(images)  # (4,16,48)
    output = model(images, t)  # (4,3,16,16)
    print(f"dit shapes: images={tuple(images.shape)} tokens={tuple(tokens.shape)} out={tuple(output.shape)} params={total_params(model)}")  # 形状与参数量
    print(f"dit adaLN-Zero init: max|ada.weight|={model.blocks[0].ada.weight.abs().max().item():.4f}")  # 门控初始为 0
    loss = F.mse_loss(output, target)  # 速度 MSE
    loss.backward()  # 反向传播
    print(f"dit grad step0: image={images.grad.norm().item():.4f} patch={model.patch_embed.proj.weight.grad.norm().item():.4f} attn={model.blocks[0].attn.in_proj_weight.grad.norm().item():.4f} ada={model.blocks[0].ada.weight.grad.norm().item():.4f} head={model.head.weight.grad.norm().item():.4f}")  # 初始化梯度
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)  # 走一步以打开门控
    optimizer.step()  # 更新参数
    optimizer.zero_grad()  # 清空梯度
    loss = F.mse_loss(model(images, t), target)  # 第二次前向
    loss.backward()  # 第二次反向
    print(f"dit after step: max|ada.weight|={model.blocks[0].ada.weight.abs().max().item():.2e} attn_grad={model.blocks[0].attn.in_proj_weight.grad.norm().item():.2e}")  # 门控打开后注意力有梯度


def main() -> None:  # 主实验
    torch.manual_seed(SEED)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device} seed={SEED}")  # 打印设备与种子
    data = make_two_moons(4096, noise=0.05).to(device)  # 合成双月数据
    print(f"data: two_moons={tuple(data.shape)}")  # 数据形状
    for time_mode in ("uniform", "logit_normal"):  # 比较两种时间采样分布
        model, loss, elapsed = train_flow(data, time_mode, device)  # 训练速度网络
        print(f"train time_mode={time_mode} steps={TRAIN_STEPS} loss_last100={loss:.5f} time={elapsed:.2f}s params={total_params(model)}")  # 训练结果
        evaluate(time_mode, model, data, device)  # 采样并评估
    dit_check(device)  # 形状与梯度检查


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
