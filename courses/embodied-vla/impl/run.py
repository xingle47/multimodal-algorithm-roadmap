"""训练最小 VLA 动作头，比较连续 MSE、离散分位 token、action chunking 与 Diffusion Policy（合成 2D 轨迹）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改模块搜索路径
import time  # 计时
from pathlib import Path  # 解析脚本位置

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从同目录导入 core

import torch  # 导入 PyTorch
import torch.nn.functional as F  # 损失函数

from core import (  # 导入本目录实现
    ACTION_SCALE,  # 动作归一化尺度
    HORIZON,  # 动作块长度
    DPEpsNet,  # 扩散策略噪声网络
    ObsEncoder,  # 扩散策略观测编码器
    VLAHead,  # VLA 动作头
    build_quantile_bins,  # 分位边界
    denormalize_actions,  # 动作反归一化
    diffusion_sample_actions,  # DDPM 采样
    discrete_token_accuracy,  # token 准确率
    encode_actions,  # 动作 token 化
    first_action_mse,  # 首步 MSE
    linear_beta_schedule,  # 扩散调度
    make_teacher_chunks,  # 教师动作块
    make_vla_data,  # 合成数据
    normalize_actions,  # 动作归一化
    q_sample,  # 前向加噪
    rollout_distance,  # 闭环评估
    total_params,  # 参数量
)  # 结束导入


def move_batch(data: dict, device: torch.device) -> dict:  # 把数据字典中的张量搬到设备
    """返回搬到目标设备的新字典。"""  # 工具说明
    moved = {}  # 新字典
    for key, value in data.items():  # 遍历字段
        moved[key] = value.to(device) if torch.is_tensor(value) else value  # 只搬张量
    return moved  # 返回新字典


def train_vla_head(data: dict, horizon: int, discrete: bool, num_bins: int, steps: int = 400, batch_size: int = 128, seed: int = 0, device: torch.device = torch.device("cpu")) -> tuple[VLAHead, torch.Tensor | None, float]:  # 训练一个动作头
    """按连续 MSE 或离散交叉熵训练，返回模型、分位边界和末步 loss。"""  # 训练说明
    torch.manual_seed(seed)  # 固定参数初始化
    model = VLAHead(horizon=horizon, discrete=discrete, num_bins=num_bins).to(device)  # 构造动作头
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # Adam 优化器
    n = data["images"].size(0)  # 样本数
    bounds = None  # 连续头不需要分位边界
    if discrete:  # 离散头按训练分布构造分位边界
        remaining_for_bins = torch.randint(horizon, HORIZON + 1, (n,), generator=torch.Generator().manual_seed(123)).to(device)  # 与训练一致的剩余步数
        teacher_for_bins = make_teacher_chunks(data["delta"], remaining_for_bins, horizon)  # (N,H,2)
        bounds = build_quantile_bins(teacher_for_bins, num_bins)  # (2,B+1)
    loss = torch.tensor(0.0)  # 占位 loss
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, n, (batch_size,), device=device)  # 随机 batch
        remaining = torch.randint(horizon, HORIZON + 1, (batch_size,), device=device)  # 剩余步数控制阶段
        phase = remaining.float() / HORIZON  # 阶段特征
        prediction = model(data["images"][index], data["start"][index], data["instruction"][index], phase)  # 预测动作块
        teacher = make_teacher_chunks(data["delta"][index], remaining, horizon)  # 真值动作块
        if discrete:  # 离散 token 交叉熵
            labels = encode_actions(teacher, bounds)  # (B,H,2) token 标签
            loss = F.cross_entropy(prediction.reshape(-1, num_bins), labels.reshape(-1))  # CE 损失
        else:  # 连续动作回归
            loss = F.mse_loss(prediction, normalize_actions(teacher))  # 归一化空间 MSE
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
    return model, bounds, loss.item()  # 返回模型、边界和末步 loss


def train_diffusion_policy(data: dict, num_diffusion_steps: int = 20, steps: int = 3000, batch_size: int = 128, obs_dim: int = 32, seed: int = 0, device: torch.device = torch.device("cpu")) -> dict:  # 训练 Diffusion Policy
    """在归一化动作块上做 epsilon 回归，返回采样所需对象。"""  # 训练说明
    torch.manual_seed(seed)  # 固定参数初始化
    betas, alphas, alphas_cumprod = linear_beta_schedule(num_diffusion_steps)  # 扩散调度
    betas = betas.to(device)  # 搬到设备
    alphas = alphas.to(device)  # 搬到设备
    alphas_cumprod = alphas_cumprod.to(device)  # 搬到设备
    obs_encoder = ObsEncoder(obs_dim=obs_dim).to(device)  # 观测编码器
    eps_model = DPEpsNet(action_dim=2 * HORIZON, obs_dim=obs_dim).to(device)  # 噪声预测网络
    optimizer = torch.optim.Adam([*obs_encoder.parameters(), *eps_model.parameters()], lr=1e-3)  # 联合训练
    n = data["images"].size(0)  # 样本数
    loss = torch.tensor(0.0)  # 占位 loss
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, n, (batch_size,), device=device)  # 随机 batch
        phase = torch.ones(batch_size, device=device)  # 初始规划阶段 phase=1
        obs = obs_encoder(data["images"][index], data["start"][index], data["instruction"][index], phase)  # 条件向量
        remaining = torch.full((batch_size,), HORIZON, device=device)  # 初始剩余步数
        teacher = make_teacher_chunks(data["delta"][index], remaining, HORIZON)  # 完整动作块
        actions = normalize_actions(teacher).reshape(batch_size, -1)  # (B,2H)
        t = torch.randint(0, num_diffusion_steps, (batch_size,), device=device)  # 随机时间步
        noise = torch.randn_like(actions)  # 真实噪声
        noisy = q_sample(actions, t, noise, alphas_cumprod)  # 加噪动作
        predicted = eps_model(noisy, t, obs)  # 预测噪声
        loss = F.mse_loss(predicted, noise)  # epsilon 回归损失
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
    result = {"eps": eps_model, "obs": obs_encoder, "betas": betas, "alphas": alphas, "alphas_cumprod": alphas_cumprod, "loss": loss.item()}  # 打包结果
    return result  # 返回结果


def main() -> None:  # 主实验
    """合成 2D 轨迹上的动作头对照实验。"""  # 实验说明
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    start_time = time.perf_counter()  # 开始计时
    print(f"device={device} horizon={HORIZON} action_scale={ACTION_SCALE}")  # 打印设置
    data = move_batch(make_vla_data(2048, seed=0), device)  # 合成训练集
    eval_data = move_batch(make_vla_data(256, seed=1), device)  # 合成评估集
    print(f"train images={tuple(data['images'].shape)} delta={tuple(data['delta'].shape)} eval_n={eval_data['images'].size(0)}")  # 打印形状

    configs = [("cont_h1", 1, False, 32), ("cont_h4", 4, False, 32), ("cont_h8", 8, False, 32), ("disc_h1_b8", 1, True, 8), ("disc_h1_b32", 1, True, 32), ("disc_h1_b128", 1, True, 128), ("disc_h8_b32", 8, True, 32)]  # 对照配置
    for name, horizon, discrete, num_bins in configs:  # 逐个训练与评估
        model, bounds, final_loss = train_vla_head(data, horizon, discrete, num_bins, device=device)  # 训练动作头
        mode = "discrete" if discrete else "continuous"  # 评估模式
        distances = rollout_distance(model, eval_data, mode, bins=bounds)  # 闭环末态距离
        first_error = first_action_mse(model, eval_data, mode, bins=bounds)  # 首步动作 MSE
        extra = ""  # 额外指标文本
        if discrete:  # 离散头报告 token 准确率
            accuracy = discrete_token_accuracy(model, eval_data, bounds)  # token 准确率
            extra = f" token_acc={accuracy:.3f}"  # 追加文本
        print(f"{name:11s} params={total_params(model):6d} loss={final_loss:.5f} first_mse_world={first_error:.6f} final_dist={distances.mean():.4f} success={(distances < 0.15).float().mean():.3f}{extra}")  # 打印结果

    policy = train_diffusion_policy(data, device=device)  # 训练扩散策略
    generator = torch.Generator(device=device).manual_seed(1234)  # 固定采样噪声
    phase_eval = torch.ones(eval_data["images"].size(0), device=device)  # 初始规划阶段
    eval_obs = policy["obs"](eval_data["images"], eval_data["start"], eval_data["instruction"], phase_eval)  # 条件向量
    samples = diffusion_sample_actions(policy["eps"], eval_obs, 2 * HORIZON, policy["betas"], policy["alphas"], policy["alphas_cumprod"], generator)  # (N,H,2) 归一化
    policy_actions = denormalize_actions(samples)  # 世界坐标动作块
    policy_final = eval_data["start"] + policy_actions.sum(dim=1)  # 顺序执行整块
    policy_dist = (policy_final - eval_data["target"]).norm(dim=1)  # 末态距离
    teacher_eval = make_teacher_chunks(eval_data["delta"], torch.full((eval_data["images"].size(0),), HORIZON, device=device), HORIZON)  # 评估真值动作块
    policy_mse = F.mse_loss(policy_actions, teacher_eval).item()  # 动作 MSE
    policy_params = total_params(policy["eps"]) + total_params(policy["obs"])  # 扩散策略总参数
    print(f"diffusion   params={policy_params:6d} loss={policy['loss']:.4f} action_mse_world={policy_mse:.6f} final_dist={policy_dist.mean():.4f} success={(policy_dist < 0.15).float().mean():.3f}")  # 打印扩散结果
    print(f"elapsed={time.perf_counter() - start_time:.2f}s")  # 打印耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
