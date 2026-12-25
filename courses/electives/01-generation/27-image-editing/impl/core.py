"""条件扩散与控制分支的最小实现（课程 27 配套）。

本文件只依赖 torch，包含四块：
1. 线性 beta 调度与前向加噪 q_sample；
2. 一个 2D 条件 DDPM 去噪器，并用 null 类训练无条件分支；
3. classifier-free guidance（CFG）采样；
4. ControlNet 风格的零卷积，以及冻结底座 + 可训练控制分支。
"""

from __future__ import annotations  # 允许类型注解延迟求值
import math  # 用于时间编码里的 log(10000)
import torch  # 导入 PyTorch 主包
from torch import nn  # 导入 nn 子模块


def linear_beta_schedule(num_steps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:  # 线性 beta 调度，返回形状 (T,)
    return torch.linspace(beta_start, beta_end, num_steps)  # 从 beta_start 均匀增加到 beta_end


def diffusion_terms(betas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 由 betas 推出 alphas 与 alpha_bar
    alphas = 1.0 - betas  # alpha_t = 1 - beta_t
    alpha_bar = torch.cumprod(alphas, dim=0)  # 累乘得到 alpha_bar_t = prod_{s<=t} alpha_s
    return alphas, alpha_bar  # 返回两个形状 (T,) 的张量


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, alpha_bar: torch.Tensor) -> torch.Tensor:  # 前向加噪：由 x_0 得到 x_t
    a_bar = alpha_bar[t].view(-1, 1)  # 按时间步取 alpha_bar，并变成 (B,1) 便于广播
    return a_bar.sqrt() * x0 + (1.0 - a_bar).sqrt() * noise  # 闭式采样 q(x_t|x_0)


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:  # 把整数时间步编码成 sin/cos 向量
    half = dim // 2  # 一半维度给 sin，一半给 cos
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)  # 不同维度用不同频率
    angles = t.float().unsqueeze(-1) * freqs.unsqueeze(0)  # (B,) 广播成 (B, half)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # 拼接后形状 (B, dim)


class ConditionalDenoiser(nn.Module):  # 小型条件去噪器：输入 (x_t, t, y)，预测噪声
    def __init__(self, num_classes: int, hidden: int = 128, time_dim: int = 32, class_dim: int = 16) -> None:  # 构造函数
        super().__init__()  # 调用父类构造函数以注册参数
        self.num_classes = num_classes  # 保存类别数，null 类用索引 num_classes
        self.time_dim = time_dim  # 保存时间编码维度，采样时复用
        self.class_embedding = nn.Embedding(num_classes + 1, class_dim)  # 多出的第 num_classes 个是 null 类
        self.net = nn.Sequential(  # 三层 MLP，从拼接特征预测二维噪声
            nn.Linear(2 + time_dim + class_dim, hidden),  # 输入是 x_t(2)+时间编码+类别编码
            nn.SiLU(),  # 平滑非线性激活
            nn.Linear(hidden, hidden),  # 隐藏层
            nn.SiLU(),  # 平滑非线性激活
            nn.Linear(hidden, 2),  # 输出与二维数据同形状的噪声
        )  # 结束 Sequential

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # x_t 形状 (B,2)，t 形状 (B,)，y 形状 (B,)
        t_emb = sinusoidal_time_embedding(t, self.time_dim)  # (B, time_dim)
        y_emb = self.class_embedding(y)  # (B, class_dim)
        h = torch.cat([x, t_emb, y_emb], dim=-1)  # (B, 2+time_dim+class_dim)
        return self.net(h)  # (B, 2)


def guided_eps(model: nn.Module, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, null_class: int, cfg_scale: float) -> torch.Tensor:  # 条件/无条件噪声预测的线性外推
    eps_cond = model(x, t, y)  # 条件分支：给定类别 y
    if cfg_scale == 1.0:  # 无引导时只用条件分支
        return eps_cond  # 直接返回条件噪声
    y_null = torch.full_like(y, null_class)  # 把类别全部换成 null 类
    eps_uncond = model(x, t, y_null)  # 无条件分支
    return eps_uncond + cfg_scale * (eps_cond - eps_uncond)  # CFG 公式：从无条件向条件方向外推


@torch.no_grad()  # 采样过程不需要构建计算图
def ddpm_sample(model: nn.Module, y: torch.Tensor, betas: torch.Tensor, alphas: torch.Tensor, alpha_bar: torch.Tensor, null_class: int, cfg_scale: float) -> torch.Tensor:  # DDPM 祖先采样
    batch_size = y.shape[0]  # 一次采样的样本数
    num_steps = betas.shape[0]  # 时间步数 T
    x = torch.randn(batch_size, 2, device=y.device)  # 从标准高斯先验开始
    for i in reversed(range(num_steps)):  # 从 T-1 反推到 0
        t = torch.full((batch_size,), i, dtype=torch.long, device=y.device)  # 当前时间步
        eps = guided_eps(model, x, t, y, null_class, cfg_scale)  # 预测噪声，可能带 CFG
        alpha = alphas[i]  # alpha_t
        beta = betas[i]  # beta_t
        alpha_bar_t = alpha_bar[i]  # alpha_bar_t
        mean = (x - beta / (1.0 - alpha_bar_t).sqrt() * eps) / alpha.sqrt()  # 后验均值
        if i > 0:  # 最后一步不再加噪声
            variance = beta * (1.0 - alpha_bar[i - 1]) / (1.0 - alpha_bar_t)  # 后验方差
            x = mean + variance.sqrt() * torch.randn_like(x)  # 采样 x_{t-1}
        else:  # i == 0
            x = mean  # 直接取均值
    return x  # 返回生成样本 (B,2)


class ZeroConv1d(nn.Module):  # ControlNet 的零卷积：初始输出恒为 0
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1) -> None:  # 构造函数
        super().__init__()  # 调用父类构造函数
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)  # 一维卷积，kernel=1 时等价 1x1 投影
        nn.init.zeros_(self.conv.weight)  # 权重初始化为 0
        nn.init.zeros_(self.conv.bias)  # 偏置也初始化为 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x 形状 (B, C, L)
        return self.conv(x)  # 输出 (B, out_channels, L)；初始时全 0


class ControlBranch(nn.Module):  # 冻结底座旁的可训练控制分支
    def __init__(self, control_dim: int, hidden: int = 64, out_dim: int = 2) -> None:  # 构造函数
        super().__init__()  # 调用父类构造函数
        self.encoder = nn.Sequential(  # 两层 MLP 提取控制特征
            nn.Linear(control_dim, hidden),  # 控制输入 -> 隐藏表示
            nn.SiLU(),  # 非线性激活
            nn.Linear(hidden, hidden),  # 第二个隐藏层
            nn.SiLU(),  # 非线性激活
        )  # 结束 Sequential
        self.zero_conv = ZeroConv1d(hidden, out_dim, kernel_size=1)  # 零卷积把特征投成噪声残差

    def forward(self, control: torch.Tensor) -> torch.Tensor:  # control 形状 (B, control_dim)
        hidden = self.encoder(control)  # (B, hidden)
        correction = self.zero_conv(hidden.unsqueeze(-1)).squeeze(-1)  # (B, out_dim, 1) -> (B, out_dim)
        return correction  # 返回要加到底座输出上的残差


def build_control_input(x_t: torch.Tensor, t: torch.Tensor, y: torch.Tensor, num_classes: int, time_dim: int) -> torch.Tensor:  # 把去噪输入拼成控制分支输入
    t_emb = sinusoidal_time_embedding(t, time_dim)  # (B, time_dim)
    y_onehot = torch.nn.functional.one_hot(y, num_classes).float()  # (B, num_classes)，转成浮点便于拼接
    return torch.cat([x_t, t_emb, y_onehot], dim=-1)  # (B, 2+time_dim+num_classes)
