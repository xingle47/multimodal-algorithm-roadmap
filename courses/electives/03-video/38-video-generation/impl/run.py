"""Train tiny per-frame and spacetime video denoisers and compare denoising metrics.

Run from the repository root:
    .venv\\Scripts\\python courses\\electives\\03-video\\38-video-generation\\impl\\run.py
"""

from __future__ import annotations  # 允许类型注解延迟求值
import math  # 计算 PSNR 需要 log10
import time  # 记录训练耗时
import torch  # 导入 PyTorch
from torch import nn  # 本文件用 nn 只是为了类型提示
import torch.nn.functional as F  # 导入 mse_loss 等函数式算子

from core import VideoDenoiser, ddim_reconstruct, make_cosine_schedule, predict_x0, q_sample  # 从同目录导入核心组件


def make_moving_blobs(num_videos: int, frames: int, size: int, seed: int) -> torch.Tensor:  # 合成“运动亮斑”视频，形状 (N,1,F,H,W)
    generator = torch.Generator().manual_seed(seed)  # 独立随机数发生器，保证可复现
    coords = torch.linspace(-1.0, 1.0, size)  # 归一化空间坐标
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")  # 网格坐标，形状都是 (size,size)
    videos = torch.empty(num_videos, 1, frames, size, size)  # 预分配视频张量
    for i in range(num_videos):  # 每条视频单独采样运动参数
        cx = torch.empty(1).uniform_(-0.35, 0.35, generator=generator).item()  # 亮斑起点 x
        cy = torch.empty(1).uniform_(-0.35, 0.35, generator=generator).item()  # 亮斑起点 y
        vx = torch.empty(1).uniform_(-0.08, 0.08, generator=generator).item()  # x 方向速度，单位是每帧
        vy = torch.empty(1).uniform_(-0.08, 0.08, generator=generator).item()  # y 方向速度
        for f in range(frames):  # 逐帧生成
            dist2 = (xx - (cx + vx * f)) ** 2 + (yy - (cy + vy * f)) ** 2  # 到当前中心的平方距离
            blob = torch.exp(-dist2 / (2.0 * 0.20 ** 2))  # 高斯亮斑，范围约 [0,1]
            videos[i, 0, f] = blob * 2.0 - 1.0  # 映射到 [-1,1]，方便扩散模型训练
    return videos  # 返回合成视频


def count_params(model: nn.Module) -> int:  # 统计可训练参数量
    return sum(p.numel() for p in model.parameters())  # 每个参数张量的元素个数求和


def compute_metrics(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float, float]:  # 计算 MSE、PSNR 和帧间差分误差
    mse = F.mse_loss(pred, target).item()  # 像素级均方误差
    psnr = 10.0 * math.log10(4.0 / max(mse, 1e-12))  # 数据范围 [-1,1]，峰值取 2，平方为 4
    pred_delta = pred[:, :, 1:] - pred[:, :, :-1]  # 预测视频的相邻帧差
    target_delta = target[:, :, 1:] - target[:, :, :-1]  # 真实视频的相邻帧差
    temp_mae = (pred_delta - target_delta).abs().mean().item()  # 帧间差分误差越小，运动越接近真实
    return mse, psnr, temp_mae  # 返回三个标量


def train_model(use_temporal: bool, train_videos: torch.Tensor, alphas_cumprod: torch.Tensor, device: torch.device, seed: int, config: dict) -> tuple[VideoDenoiser, list[float]]:  # 训练一个去噪器
    torch.manual_seed(seed)  # 重置 CPU 随机种子，使两个模型的共享层初始值一致
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:  # 如果设备支持 CUDA 且有可见卡
        torch.cuda.manual_seed_all(seed)  # 同步 CUDA 随机种子
    model = VideoDenoiser(in_channels=1, channels=config["channels"], num_blocks=config["blocks"], time_dim=config["time_dim"], num_frames=config["frames"], use_temporal=use_temporal, num_heads=2).to(device)  # 创建去噪器并移动到设备
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.0)  # AdamW 优化器
    generator = torch.Generator().manual_seed(seed + 1)  # 独立控制 batch、噪声和时间步的随机数
    num_steps = alphas_cumprod.shape[0]  # 扩散总步数
    losses = []  # 记录每一步的 loss
    model.train()  # 切换到训练模式
    for step in range(config["steps"]):  # 训练循环
        batch_idx = torch.randint(0, train_videos.shape[0], (config["batch_size"],), generator=generator)  # 随机抽视频
        x0 = train_videos[batch_idx].to(device)  # 干净视频，形状 (B,C,F,H,W)
        eps = torch.randn(x0.shape, generator=generator).to(device)  # 标准高斯噪声
        t_idx = torch.randint(0, num_steps, (config["batch_size"],), generator=generator).to(device)  # 每个样本随机时间步
        x_t = q_sample(x0, eps, t_idx, alphas_cumprod)  # 前向加噪
        t_cont = t_idx.float() / num_steps  # 连续时间，范围约 [0,1)
        eps_pred = model(x_t, t_cont)  # 模型预测噪声
        loss = F.mse_loss(eps_pred, eps)  # epsilon 预测的均方误差
        optimizer.zero_grad(set_to_none=True)  # 清空上一步梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        losses.append(loss.item())  # 记录 loss 数值
        if step % 50 == 0 or step == config["steps"] - 1:  # 每 50 步或最后一步打印
            print(f"  step={step:03d} loss={loss.item():.4f}")  # 打印当前 loss
    return model, losses  # 返回训练好的模型和 loss 历史


def denoise_rows(model: VideoDenoiser, videos: torch.Tensor, t_values: list[int], noises: dict, alphas_cumprod: torch.Tensor, device: torch.device) -> list[tuple]:  # 在不同噪声水平下评估 x0 预测
    model.eval()  # 切换到评估模式
    rows = []  # 保存每个 t 的指标
    num_steps = alphas_cumprod.shape[0]  # 扩散总步数
    with torch.no_grad():  # 关闭梯度记录
        for t in t_values:  # 遍历噪声水平
            x0 = videos.to(device)  # 验证视频
            eps = noises[t].to(device)  # 固定的验证噪声
            t_idx = torch.full((x0.shape[0],), t, dtype=torch.long, device=device)  # 每个样本同一时间步
            x_t = q_sample(x0, eps, t_idx, alphas_cumprod)  # 加噪
            eps_pred = model(x_t, t_idx.float() / num_steps)  # 预测噪声
            x0_pred = predict_x0(x_t, eps_pred, t_idx, alphas_cumprod)  # 反推干净视频
            mse, psnr, temp_mae = compute_metrics(x0_pred, x0)  # 计算指标
            rows.append((t, mse, psnr, temp_mae))  # 保存一行结果
    return rows  # 返回结果列表


def reconstruct_row(model: VideoDenoiser, videos: torch.Tensor, t_start: int, noise: torch.Tensor, alphas_cumprod: torch.Tensor, device: torch.device, ddim_steps: int) -> tuple[float, float, float]:  # 从固定噪声步做 DDIM 重建
    model.eval()  # 评估模式
    x0 = videos.to(device)  # 验证视频
    t_idx = torch.full((x0.shape[0],), t_start, dtype=torch.long, device=device)  # 所有样本同一起点
    x_t = q_sample(x0, noise.to(device), t_idx, alphas_cumprod)  # 按同一噪声加噪
    rec = ddim_reconstruct(model, x_t, t_start, alphas_cumprod, ddim_steps)  # 逐步去噪
    return compute_metrics(rec, x0)  # 返回最终重建指标


def main() -> None:  # 实验入口
    seed = 2024  # 全局随机种子
    torch.manual_seed(seed)  # 设置 CPU 随机种子
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:  # 有可见 GPU 时
        torch.cuda.manual_seed_all(seed)  # 设置 CUDA 随机种子
    device = torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu")  # 自动选择设备
    frames = 8  # 每条视频 8 帧
    size = 12  # 每帧 12x12
    num_diffusion_steps = 100  # 扩散总步数
    config = {"channels": 16, "blocks": 2, "time_dim": 64, "frames": frames, "steps": 300, "batch_size": 16, "lr": 2e-3}  # 训练超参
    train_videos = make_moving_blobs(512, frames, size, seed=0)  # 合成训练集 512 条
    val_videos = make_moving_blobs(64, frames, size, seed=1)  # 合成验证集 64 条
    _, alphas_cumprod = make_cosine_schedule(num_diffusion_steps)  # 余弦噪声调度，只要 alpha_bar
    alphas_cumprod = alphas_cumprod.to(device)  # 调度移到设备
    print(f"device={device} seed={seed}")  # 打印设备和种子
    print(f"train_videos={tuple(train_videos.shape)} val_videos={tuple(val_videos.shape)}")  # 打印数据形状
    print(f"config={config}")  # 打印训练配置
    start = time.perf_counter()  # 开始计时
    print("[independent] training")  # 标记逐帧独立模型
    model_independent, losses_independent = train_model(False, train_videos, alphas_cumprod, device, seed, config)  # 训练逐帧模型
    print("[temporal] training")  # 标记时空联合模型
    model_temporal, losses_temporal = train_model(True, train_videos, alphas_cumprod, device, seed, config)  # 训练时空模型
    elapsed = time.perf_counter() - start  # 训练总耗时
    print(f"params independent={count_params(model_independent):,} temporal={count_params(model_temporal):,}")  # 参数量
    print(f"train_time_seconds={elapsed:.2f}")  # 训练耗时
    tail_independent = sum(losses_independent[-20:]) / 20.0  # 逐帧模型最后 20 步平均 loss
    tail_temporal = sum(losses_temporal[-20:]) / 20.0  # 时空模型最后 20 步平均 loss
    print(f"loss first/last20 independent={losses_independent[0]:.4f}/{tail_independent:.4f} temporal={losses_temporal[0]:.4f}/{tail_temporal:.4f}")  # 两个模型的 loss
    t_values = [10, 30, 50, 70]  # 评估用的四个噪声水平
    noise_generator = torch.Generator().manual_seed(777)  # 固定验证噪声
    noises = {t: torch.randn(val_videos.shape, generator=noise_generator) for t in t_values}  # 每个 t 一份相同的噪声
    rows_independent = denoise_rows(model_independent, val_videos, t_values, noises, alphas_cumprod, device)  # 逐帧模型指标
    rows_temporal = denoise_rows(model_temporal, val_videos, t_values, noises, alphas_cumprod, device)  # 时空模型指标
    print("denoising (x0 prediction) on validation videos:")  # 标题
    print(f"{'t':>3} | {'ind MSE':>9} {'ind PSNR':>9} {'ind tMAE':>9} | {'tmp MSE':>9} {'tmp PSNR':>9} {'tmp tMAE':>9}")  # 表头
    for row_i, row_t in zip(rows_independent, rows_temporal):  # 逐时间步对齐打印
        print(f"{row_i[0]:>3} | {row_i[1]:>9.5f} {row_i[2]:>9.3f} {row_i[3]:>9.4f} | {row_t[1]:>9.5f} {row_t[2]:>9.3f} {row_t[3]:>9.4f}")  # 打印一行指标
    mean_independent = [sum(row[i] for row in rows_independent) / len(rows_independent) for i in range(1, 4)]  # 逐帧模型四个时间步的平均
    mean_temporal = [sum(row[i] for row in rows_temporal) / len(rows_temporal) for i in range(1, 4)]  # 时空模型四个时间步的平均
    print(f"mean independent/temporal: MSE={mean_independent[0]:.5f}/{mean_temporal[0]:.5f} PSNR={mean_independent[1]:.3f}/{mean_temporal[1]:.3f} tMAE={mean_independent[2]:.4f}/{mean_temporal[2]:.4f}")  # 平均指标
    rec_t_start = 50  # 重建起点
    rec_steps = 25  # DDIM 步数
    rec_generator = torch.Generator().manual_seed(888)  # 固定重建噪声
    rec_noise = torch.randn(val_videos.shape, generator=rec_generator)  # 一份验证噪声
    rec_independent = reconstruct_row(model_independent, val_videos, rec_t_start, rec_noise, alphas_cumprod, device, rec_steps)  # 逐帧模型重建
    rec_temporal = reconstruct_row(model_temporal, val_videos, rec_t_start, rec_noise, alphas_cumprod, device, rec_steps)  # 时空模型重建
    print(f"DDIM reconstruction from t={rec_t_start} ({rec_steps} steps):")  # 标题
    print(f"independent MSE={rec_independent[0]:.5f} PSNR={rec_independent[1]:.3f} tMAE={rec_independent[2]:.4f}")  # 逐帧重建指标
    print(f"temporal    MSE={rec_temporal[0]:.5f} PSNR={rec_temporal[1]:.3f} tMAE={rec_temporal[2]:.4f}")  # 时空重建指标


if __name__ == "__main__":  # 只有直接运行脚本时才执行
    main()  # 开始实验
