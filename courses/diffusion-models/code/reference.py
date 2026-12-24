# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""2D DDPM/DDIM/CFG 机制实验：加噪、epsilon 预测、采样与引导。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import math  # 正弦时间嵌入用到 log/exp
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 导入函数式接口

NULL_LABEL = 2  # CFG 使用的空条件标签


def make_two_moons(n: int, noise: float = 0.08) -> tuple[torch.Tensor, torch.Tensor]:  # 合成双月数据
    """生成 n 个双月分布点，返回点和 0/1 标签。"""  # 函数说明
    n0 = n // 2  # 第一类样本数
    n1 = n - n0  # 第二类样本数
    theta0 = torch.rand(n0) * math.pi  # 第一类角度参数
    theta1 = torch.rand(n1) * math.pi  # 第二类角度参数
    x0 = torch.stack([torch.cos(theta0), torch.sin(theta0)], dim=1)  # 上方弯月
    x1 = torch.stack([1.0 - torch.cos(theta1), 0.5 - torch.sin(theta1)], dim=1)  # 下方弯月
    x0 = x0 + noise * torch.randn_like(x0)  # 给上方弯月加噪
    x1 = x1 + noise * torch.randn_like(x1)  # 给下方弯月加噪
    x = torch.cat([x0, x1], dim=0)  # 拼接两类点 (n,2)
    y = torch.cat([torch.zeros(n0, dtype=torch.long), torch.ones(n1, dtype=torch.long)], dim=0)  # 类别 (n,)
    order = torch.randperm(n)  # 打乱顺序
    return x[order], y[order]  # 返回点与标签


def sinusoidal_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:  # 时间步正弦嵌入
    """把整数时间步映射为 dim 维向量。"""  # 函数说明
    half = dim // 2  # sin 与 cos 各占一半维度
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)  # 几何频率
    angle = t.float().unsqueeze(1) * freq.unsqueeze(0)  # (B,half)
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=1)  # (B,dim)


class EpsNet(nn.Module):  # 条件噪声预测 MLP
    def __init__(self, hidden: int = 128, time_dim: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.time_dim = time_dim  # 时间嵌入维度
        self.label_embed = nn.Embedding(3, time_dim)  # 0/1 类与 NULL 的嵌入
        self.mlp = nn.Sequential(  # 三层 MLP
            nn.Linear(2 + time_dim + time_dim, hidden),  # 输入 x、t、y
            nn.SiLU(),  # 激活
            nn.Linear(hidden, hidden),  # 隐藏层
            nn.SiLU(),  # 激活
            nn.Linear(hidden, 2),  # 输出二维 epsilon
        )  # 结束 MLP

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # 预测噪声
        te = sinusoidal_embedding(t, self.time_dim)  # (B,time_dim)
        ye = self.label_embed(y)  # (B,time_dim)
        h = torch.cat([x, te, ye], dim=1)  # (B,2+2*time_dim)
        return self.mlp(h)  # (B,2)


def linear_beta_schedule(num_steps: int, beta_start: float = 1e-4, beta_end: float = 0.02):  # 线性 beta 调度
    betas = torch.linspace(beta_start, beta_end, num_steps)  # beta_t
    alphas = 1.0 - betas  # alpha_t = 1-beta_t
    alphas_cumprod = torch.cumprod(alphas, dim=0)  # alpha_bar_t
    return betas, alphas, alphas_cumprod  # 返回三项


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, alphas_cumprod: torch.Tensor) -> torch.Tensor:  # 前向加噪闭式
    alpha_bar = alphas_cumprod.to(x0.device)[t].view(-1, 1)  # (B,1)
    return alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise  # x_t = sqrt(a_bar)x0+sqrt(1-a_bar)eps


def epsilon_cfg(model: nn.Module, x: torch.Tensor, t: torch.Tensor, labels: torch.Tensor, guidance_scale: float) -> torch.Tensor:  # classifier-free guidance
    eps_cond = model(x, t, labels)  # 条件分支
    if guidance_scale == 1.0:  # w=1 等价于纯条件
        return eps_cond  # 直接返回
    null = torch.full_like(labels, NULL_LABEL)  # 空条件标签
    eps_uncond = model(x, t, null)  # 无条件分支
    return eps_uncond + guidance_scale * (eps_cond - eps_uncond)  # eps_u + w(eps_c-eps_u)


@torch.no_grad()  # 采样不记录梯度
def ddpm_sample(model: nn.Module, labels: torch.Tensor, betas: torch.Tensor, alphas: torch.Tensor, alphas_cumprod: torch.Tensor, guidance_scale: float = 1.0, generator: torch.Generator | None = None) -> torch.Tensor:  # DDPM 祖先采样
    device = labels.device  # 设备
    num_steps = betas.numel()  # 总步数
    x = torch.randn(labels.numel(), 2, generator=generator, device=device)  # 初始噪声 (B,2)
    for t_index in reversed(range(num_steps)):  # 从 T-1 到 0
        t = torch.full((labels.numel(),), t_index, device=device, dtype=torch.long)  # 时间批 (B,)
        eps = epsilon_cfg(model, x, t, labels, guidance_scale)  # 预测噪声 (B,2)
        mean = (x - betas[t_index] / (1.0 - alphas_cumprod[t_index]).sqrt() * eps) / alphas[t_index].sqrt()  # 后验均值
        if t_index > 0:  # 非最后一步
            noise = torch.randn(x.shape, generator=generator, device=device)  # 采样新噪声
            x = mean + betas[t_index].sqrt() * noise  # 加噪得到 x_{t-1}
        else:  # 最后一步
            x = mean  # 不加噪
    return x  # 返回样本 (B,2)


@torch.no_grad()  # 采样不记录梯度
def ddim_sample(model: nn.Module, labels: torch.Tensor, alphas_cumprod: torch.Tensor, steps: int = 50, guidance_scale: float = 1.0, generator: torch.Generator | None = None) -> torch.Tensor:  # DDIM 确定性采样
    device = labels.device  # 设备
    total_steps = alphas_cumprod.numel()  # 训练总步数
    x = torch.randn(labels.numel(), 2, generator=generator, device=device)  # 初始噪声
    timesteps = torch.linspace(total_steps - 1, 0, steps, device=device).round().long()  # 选取子序列
    for i, t_value in enumerate(timesteps):  # 逐子步
        t = t_value.expand(labels.numel())  # (B,)
        eps = epsilon_cfg(model, x, t, labels, guidance_scale)  # 预测噪声
        alpha_t = alphas_cumprod[int(t_value)]  # alpha_bar_t
        x0 = (x - (1.0 - alpha_t).sqrt() * eps) / alpha_t.sqrt()  # 先预测 x0
        prev_t = int(timesteps[i + 1]) if i + 1 < len(timesteps) else -1  # 上一个子步
        alpha_prev = alphas_cumprod[prev_t] if prev_t >= 0 else torch.ones((), device=device)  # alpha_bar_{t-1}
        x = alpha_prev.sqrt() * x0 + (1.0 - alpha_prev).sqrt() * eps  # eta=0 的 DDIM 更新
    return x  # 返回样本


def nearest_neighbor_metrics(samples: torch.Tensor, labels: torch.Tensor, real_x: torch.Tensor, real_y: torch.Tensor) -> dict[str, float]:  # 最近邻质量指标
    dist = torch.cdist(samples, real_x)  # (N,M) 欧氏距离
    nn_dist = dist.min(dim=1).values.mean().item()  # 生成点到真实集的平均最近距离
    nn_index = dist.argmin(dim=1)  # 最近真实点下标
    class_match = (real_y[nn_index] == labels).float().mean().item()  # 最近真实点标签与条件类别一致率
    coverage = nn_index.unique().numel() / real_x.size(0)  # 被生成样本命中的真实点比例
    result = {"nn_dist": nn_dist, "class_match": class_match, "coverage": coverage}  # 汇总
    for c in (0, 1):  # 逐类统计
        mask = labels == c  # 当前类样本
        if mask.any():  # 有样本时
            d = torch.cdist(samples[mask], real_x[real_y == c]).min(dim=1).values.mean().item()  # 到同类真实点的距离
            result[f"nn_dist_class{c}"] = d  # 记录
    return result  # 返回指标


def total_params(model: nn.Module) -> int:  # 统计参数量
    return sum(p.numel() for p in model.parameters())  # 累加
