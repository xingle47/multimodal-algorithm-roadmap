# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""2D conditional flow matching：线性路径、velocity 回归、Euler/Heun 采样与极简 DiT。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import math  # 正弦时间嵌入
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 函数式接口


def make_two_moons(n: int = 4096, noise: float = 0.05) -> torch.Tensor:  # 合成双月数据
    """生成 n 个双月分布点 (n,2)，noise 为高斯扰动幅度。"""  # 函数说明
    n0 = n // 2  # 第一类样本数
    n1 = n - n0  # 第二类样本数
    theta0 = torch.rand(n0) * math.pi  # 第一类角度参数
    x0 = torch.stack([torch.cos(theta0), torch.sin(theta0)], dim=1)  # 上方弯月
    theta1 = torch.rand(n1) * math.pi  # 第二类角度参数
    x1 = torch.stack([1.0 - torch.cos(theta1), 0.5 - torch.sin(theta1)], dim=1)  # 下方弯月
    x0 = x0 + noise * torch.randn_like(x0)  # 给上方弯月加噪
    x1 = x1 + noise * torch.randn_like(x1)  # 给下方弯月加噪
    x = torch.cat([x0, x1], dim=0)  # 拼接两类点 (n,2)
    order = torch.randperm(n)  # 打乱顺序
    return x[order]  # 返回打乱后的点


def sinusoidal_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:  # 时间正弦嵌入
    """把 t in [0,1] 映射成 dim 维 sin/cos 向量。"""  # 函数说明
    half = dim // 2  # sin 与 cos 各占一半
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)  # 几何频率
    angle = t.float().unsqueeze(1) * freq.unsqueeze(0)  # (B,half)
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=1)  # (B,dim)


class VelocityMLP(nn.Module):  # 2D 速度场网络
    """输入 (x_t, t)，输出速度 v，用于线性路径 flow matching。"""  # 类说明

    def __init__(self, hidden: int = 128, time_dim: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.time_dim = time_dim  # 时间嵌入维度
        self.mlp = nn.Sequential(  # 三层 MLP
            nn.Linear(2 + time_dim, hidden),  # 输入 x_t 与时间嵌入
            nn.SiLU(),  # 激活
            nn.Linear(hidden, hidden),  # 隐藏层
            nn.SiLU(),  # 激活
            nn.Linear(hidden, hidden),  # 隐藏层
            nn.SiLU(),  # 激活
            nn.Linear(hidden, 2),  # 输出二维速度
        )  # 结束 MLP

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:  # 预测速度
        h = torch.cat([x, sinusoidal_embedding(t, self.time_dim)], dim=1)  # (B,2+time_dim)
        return self.mlp(h)  # (B,2)


def sample_times(batch: int, mode: str = "uniform", device: torch.device | str = "cpu") -> torch.Tensor:  # 时间采样
    """uniform 均匀采样；logit_normal 偏向 t≈0.5。"""  # 函数说明
    if mode == "uniform":  # 均匀
        return torch.rand(batch, device=device)  # U(0,1)
    if mode == "logit_normal":  # logit-normal
        return torch.sigmoid(torch.randn(batch, device=device))  # sigmoid(N(0,1))
    raise ValueError(f"unknown time mode: {mode}")  # 未知模式报错


def flow_matching_loss(model: VelocityMLP, x1: torch.Tensor, time_mode: str = "uniform") -> torch.Tensor:  # 条件流匹配损失
    """采样 x0~N(0,I) 与 t，构造 x_t=(1-t)x0+t*x1，回归 v=x1-x0。"""  # 函数说明
    x0 = torch.randn_like(x1)  # 噪声
    t = sample_times(x1.size(0), time_mode, x1.device)  # (B,)
    t_view = t.view(-1, 1)  # (B,1)
    x_t = (1.0 - t_view) * x0 + t_view * x1  # (B,2) 线性插值
    target = x1 - x0  # (B,2) 目标速度
    prediction = model(x_t, t)  # (B,2) 预测速度
    return F.mse_loss(prediction, target)  # 速度 MSE


@torch.no_grad()  # 采样不记录梯度
def sample_euler(model: VelocityMLP, x0: torch.Tensor, steps: int = 10) -> torch.Tensor:  # Euler 采样
    """从 t=0 积分到 t=1：x <- x + dt * v(x,t)。"""  # 函数说明
    dt = 1.0 / steps  # 步长
    for step in range(steps):  # 逐时间步
        t = torch.full((x0.size(0),), step * dt, device=x0.device)  # (B,)
        velocity = model(x0, t)  # (B,2)
        x0 = x0 + dt * velocity  # Euler 一步
    return x0  # 终点样本


@torch.no_grad()  # 采样不记录梯度
def sample_heun(model: VelocityMLP, x0: torch.Tensor, steps: int = 10) -> torch.Tensor:  # Heun 采样
    """二阶预测-校正：先用 Euler 预测，再用两端速度平均校正。"""  # 函数说明
    dt = 1.0 / steps  # 步长
    for step in range(steps):  # 逐时间步
        t = torch.full((x0.size(0),), step * dt, device=x0.device)  # (B,)
        v1 = model(x0, t)  # 起点速度 (B,2)
        x_pred = x0 + dt * v1  # Euler 预测
        t_next = torch.full((x0.size(0),), (step + 1) * dt, device=x0.device)  # (B,)
        v2 = model(x_pred, t_next)  # 终点速度 (B,2)
        x0 = x0 + 0.5 * dt * (v1 + v2)  # 梯形校正
    return x0  # 终点样本


def flow_metrics(samples: torch.Tensor, real: torch.Tensor, radius: float = 0.15) -> dict[str, float]:  # 采样质量代理指标
    """平均最近邻距离与落在数据点 radius 内的比例（仅 2D toy 代理）。"""  # 函数说明
    dist = torch.cdist(samples, real)  # (N,M) 欧氏距离
    nn_dist = dist.min(dim=1).values  # (N,) 每个样本到最近真实点的距离
    return {"nn_dist": nn_dist.mean().item(), "near_frac": (nn_dist < radius).float().mean().item()}  # 返回指标


class PatchEmbed(nn.Module):  # patchify
    """用 stride=patch_size 的卷积把图像切成 token。"""  # 类说明

    def __init__(self, in_channels: int = 3, patch_size: int = 4, dim: int = 48, image_size: int = 16) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.grid = image_size // patch_size  # 每边 patch 数
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)  # 卷积 patchify

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # (B,C,H,W) -> (B,N,dim)
        tokens = self.proj(images)  # (B,dim,grid,grid)
        return tokens.flatten(2).transpose(1, 2)  # (B,grid*grid,dim)


class DiTBlock(nn.Module):  # adaLN-Zero Transformer block
    """无仿射 LN + 6 路调制 + 注意力 + MLP，残差门控初始化为 0。"""  # 类说明

    def __init__(self, dim: int = 48, heads: int = 4, mlp_ratio: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)  # 无仿射 LN
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)  # 自注意力
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)  # 无仿射 LN
        self.mlp = nn.Sequential(  # 逐 token MLP
            nn.Linear(dim, dim * mlp_ratio),  # 扩张
            nn.GELU(),  # 激活
            nn.Linear(dim * mlp_ratio, dim),  # 还原维度
        )  # 结束 MLP
        self.ada = nn.Linear(dim, 6 * dim)  # 产生 6 路 shift/scale/gate
        nn.init.zeros_(self.ada.weight)  # adaLN-Zero：调制权重初始化为 0
        nn.init.zeros_(self.ada.bias)  # adaLN-Zero：调制偏置初始化为 0

    def forward(self, tokens: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:  # (B,N,D) 与 (B,D) -> (B,N,D)
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(6, dim=-1)  # 6 路调制
        h = self.norm1(tokens) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)  # 调制后的 LN
        attn_out, _ = self.attn(h, h, h, need_weights=False)  # 自注意力输出
        tokens = tokens + gate1.unsqueeze(1) * attn_out  # 门控残差
        h2 = self.norm2(tokens) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)  # 第二次调制
        tokens = tokens + gate2.unsqueeze(1) * self.mlp(h2)  # 门控残差
        return tokens  # 输出 token


class TinyDiT(nn.Module):  # 极简 DiT
    """patchify + 位置编码 + 若干 adaLN-Zero block + 线性输出速度。"""  # 类说明

    def __init__(self, image_size: int = 16, patch_size: int = 4, in_channels: int = 3, dim: int = 48, depth: int = 2, heads: int = 4, time_dim: int = 48) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.time_dim = time_dim  # 时间嵌入维度
        self.patch_size = patch_size  # patch 边长
        self.in_channels = in_channels  # 输入通道
        self.patch_embed = PatchEmbed(in_channels, patch_size, dim, image_size)  # patchify
        self.grid = image_size // patch_size  # 每边 patch 数
        self.pos = nn.Parameter(torch.zeros(1, self.grid * self.grid, dim))  # 可学习位置编码
        self.time_mlp = nn.Sequential(  # 时间条件 MLP
            nn.Linear(time_dim, dim),  # time_dim -> dim
            nn.SiLU(),  # 激活
            nn.Linear(dim, dim),  # dim -> dim
        )  # 结束时间 MLP
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])  # 堆叠 block
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)  # 最终无仿射 LN
        self.ada_final = nn.Linear(dim, 2 * dim)  # 最终 shift/scale
        self.head = nn.Linear(dim, patch_size * patch_size * in_channels)  # 每个 token 输出 patch 像素

    def forward(self, images: torch.Tensor, t: torch.Tensor) -> torch.Tensor:  # (B,3,16,16),(B,) -> (B,3,16,16)
        tokens = self.patch_embed(images) + self.pos  # (B,N,D)
        cond = self.time_mlp(sinusoidal_embedding(t, self.time_dim))  # (B,D)
        for block in self.blocks:  # 逐 block
            tokens = block(tokens, cond)  # adaLN-Zero 残差
        shift, scale = self.ada_final(cond).chunk(2, dim=-1)  # 最终调制
        h = self.norm(tokens) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)  # (B,N,D)
        out = self.head(h)  # (B,N,patch^2*C)
        b = images.size(0)  # batch 大小
        out = out.reshape(b, self.grid, self.grid, self.patch_size, self.patch_size, self.in_channels)  # 按网格拆 patch
        out = out.permute(0, 5, 1, 3, 2, 4)  # (B,C,gh,p,gw,p)
        out = out.reshape(b, self.in_channels, self.grid * self.patch_size, self.grid * self.patch_size)  # (B,C,H,W)
        return out  # 输出速度场（与图像同形）


def total_params(model: nn.Module) -> int:  # 统计参数量
    return sum(p.numel() for p in model.parameters())  # 累加可训练参数
