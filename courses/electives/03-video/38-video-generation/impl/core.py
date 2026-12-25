"""Toy video diffusion with a factorized spacetime denoiser.

Two denoisers share the same spatial backbone:
  * ``use_temporal=False``: every frame is denoised independently (image baseline).
  * ``use_temporal=True``: temporal self-attention exchanges information across frames.
This is a mechanism-level teaching implementation, not the full VDM model.
"""

from __future__ import annotations  # 允许类型注解延迟求值，便于写复杂类型
import math  # 导入 sqrt、log 等数学函数
import torch  # 导入 PyTorch 主包
from torch import nn  # 导入 nn，后面用 Module、Linear、Conv2d 等
import torch.nn.functional as F  # 导入函数式算子，如 silu、mse_loss


def make_cosine_schedule(num_steps: int, s: float = 0.008) -> tuple[torch.Tensor, torch.Tensor]:  # 余弦噪声调度，返回 beta 和 alpha_bar
    steps = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps  # 时间轴 t/T，范围 0 到 1
    f = torch.cos(((steps + s) / (1.0 + s)) * math.pi / 2.0) ** 2  # 余弦调度里的 f(t)
    alpha_bar = f / f[0]  # 除以 f(0) 做归一化，使 alpha_bar[0] 接近 1
    alpha_bar = alpha_bar.clamp(1e-8, 1.0 - 1e-8)  # 夹紧，避免后续开方或除零
    alphas = alpha_bar[1:] / alpha_bar[:-1]  # 相邻 alpha_bar 的比值就是每步的 alpha
    betas = (1.0 - alphas).clamp(1e-8, 0.999)  # 由 alpha 得到 beta
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)  # 用夹紧后的 beta 重新累计 alpha_bar
    return betas.float(), alphas_cumprod.float()  # 返回 float32，长度均为 num_steps


def q_sample(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, alphas_cumprod: torch.Tensor) -> torch.Tensor:  # 前向加噪 q(x_t | x_0)
    a = alphas_cumprod[t].view(-1, 1, 1, 1, 1)  # 取出每个样本的 alpha_bar 并广播成 5D
    return a.sqrt() * x0 + (1.0 - a).sqrt() * eps  # 标准 DDPM 前向公式，逐元素计算


def predict_x0(x_t: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, alphas_cumprod: torch.Tensor) -> torch.Tensor:  # 由噪声预测反推干净视频
    a = alphas_cumprod[t].view(-1, 1, 1, 1, 1)  # 每个样本的 alpha_bar，广播成 5D
    return (x_t - (1.0 - a).sqrt() * eps) / a.sqrt()  # 解出 x_0 的估计


def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:  # 把连续时间 t 映射为正弦向量
    half = dim // 2  # 正弦与余弦各占一半维度
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)  # 几何级数频率
    args = t[:, None] * freqs[None, :]  # 每个时间点乘每个频率，形状 (B, half)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # 拼接 sin 和 cos，形状 (B, dim)


class SpatialResBlock(nn.Module):  # 带时间条件注入的二维残差块
    def __init__(self, channels: int, time_dim: int, groups: int = 4) -> None:  # channels 是特征通道数
        super().__init__()  # 调用 nn.Module 构造函数，注册参数
        self.norm1 = nn.GroupNorm(groups, channels)  # 第一层归一化
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)  # 第一层 3x3 卷积，保持分辨率
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * channels))  # 时间条件生成缩放和平移
        self.norm2 = nn.GroupNorm(groups, channels)  # 第二层归一化
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)  # 第二层 3x3 卷积

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:  # x 是 (N,C,H,W)，temb 是 (N,time_dim)
        h = self.norm1(x)  # 先归一化
        h = F.silu(h)  # SiLU 激活
        h = self.conv1(h)  # 第一次卷积
        scale_shift = self.time_mlp(temb)  # 时间条件经过 MLP
        scale, shift = scale_shift.chunk(2, dim=-1)  # 拆成缩放与平移
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]  # 按通道做仿射调制
        h = self.norm2(h)  # 第二次归一化
        h = F.silu(h)  # 第二次激活
        h = self.conv2(h)  # 第二次卷积
        return x + h  # 残差相加


class TemporalAttention(nn.Module):  # 在帧维上做自注意力，把空间位置当作 batch
    def __init__(self, channels: int, num_heads: int, num_frames: int) -> None:  # channels 要能被 num_heads 整除
        super().__init__()  # 注册参数
        self.num_heads = num_heads  # 注意力头数
        self.head_dim = channels // num_heads  # 每个头的维度
        self.num_frames = num_frames  # 训练时固定的最大帧数
        self.norm = nn.LayerNorm(channels)  # 注意力前的层归一化
        self.qkv = nn.Linear(channels, 3 * channels)  # 一次投影出 Q、K、V
        self.proj = nn.Linear(channels, channels)  # 输出投影
        self.rel_pos = nn.Parameter(torch.zeros(2 * num_frames - 1))  # 相对帧偏移的可学习偏置

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 输入 x 形状为 (B,C,F,H,W)
        B, C, T, H, W = x.shape  # 解包五维形状，T 是帧数
        tokens = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, T, C)  # 每个空间位置得到长度 T 的序列
        h = self.norm(tokens)  # 对特征维做归一化
        qkv = self.qkv(h)  # 线性投影，得到 3C 维
        q, k, v = qkv.chunk(3, dim=-1)  # 拆成 Q、K、V
        q = q.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)  # 形状 (N, heads, T, d)
        k = k.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)  # 形状 (N, heads, T, d)
        v = v.view(B * H * W, T, self.num_heads, self.head_dim).transpose(1, 2)  # 形状 (N, heads, T, d)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # 注意力分数，形状 (N, heads, T, T)
        idx = torch.arange(T, device=x.device)  # 帧编号 0 到 T-1
        rel = idx[:, None] - idx[None, :] + (self.num_frames - 1)  # 相对偏移加上偏移量，得到非负索引
        scores = scores + self.rel_pos[rel][None, None]  # 给相对位置加偏置，形状 (T,T) 广播到 (N,heads,T,T)
        attn = torch.softmax(scores, dim=-1)  # 在帧维度做 softmax
        out = attn @ v  # 按注意力权重加权求和
        out = out.transpose(1, 2).reshape(B * H * W, T, C)  # 合并多个头
        out = self.proj(out)  # 输出投影
        out = tokens + out  # 残差连接
        out = out.view(B, H, W, T, C)  # 拆回 batch、空间、帧、通道
        return out.permute(0, 4, 3, 1, 2)  # 返回 (B,C,T,H,W)


class VideoDenoiser(nn.Module):  # 可切换逐帧或时空联合的视频去噪器
    def __init__(self, in_channels: int = 1, channels: int = 16, num_blocks: int = 2, time_dim: int = 64, num_frames: int = 8, use_temporal: bool = False, num_heads: int = 2, groups: int = 4) -> None:  # 模型配置
        super().__init__()  # 注册子模块
        self.in_channels = in_channels  # 输入通道数
        self.channels = channels  # 隐藏特征通道数
        self.time_dim = time_dim  # 时间 embedding 维度
        self.use_temporal = use_temporal  # 是否启用时间注意力
        self.in_conv = nn.Conv2d(in_channels, channels, 3, padding=1)  # 输入卷积
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))  # 时间 embedding 后处理
        self.blocks = nn.ModuleList([SpatialResBlock(channels, time_dim, groups) for _ in range(num_blocks)])  # 空间残差块堆叠
        self.out_norm = nn.GroupNorm(groups, channels)  # 输出前归一化
        self.out_conv = nn.Conv2d(channels, in_channels, 3, padding=1)  # 输出卷积，回到输入通道数
        self.temporal = nn.ModuleList([TemporalAttention(channels, num_heads, num_frames) for _ in range(num_blocks)]) if use_temporal else nn.ModuleList()  # 时间注意力堆叠，放在共享层之后以保持初始化一致

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:  # x 是 (B,C,T,H,W)，t 是 (B,) 的连续时间
        B, C_in, T, H, W = x.shape  # 解包输入形状，T 是帧数
        temb = sinusoidal_time_embedding(t, self.time_dim)  # 把连续时间编码成正弦向量，形状 (B,time_dim)
        temb = self.time_mlp(temb)  # 再过两层线性变换
        h = x.permute(0, 2, 1, 3, 4).reshape(B * T, C_in, H, W)  # 把帧维折进 batch，得到 (B*T,C,H,W)
        h = self.in_conv(h)  # 输入卷积，通道从 C_in 变成 channels
        temb_frames = temb[:, None, :].expand(B, T, -1).reshape(B * T, self.time_dim)  # 每帧复制同一份时间条件
        for i, block in enumerate(self.blocks):  # 逐个残差块
            h = block(h, temb_frames)  # 空间卷积与条件注入
            if self.use_temporal:  # 只有时空联合模型才跨帧混合
                h = h.view(B, T, self.channels, H, W).permute(0, 2, 1, 3, 4)  # 恢复成 (B,C,T,H,W)
                h = self.temporal[i](h)  # 时间自注意力
                h = h.permute(0, 2, 1, 3, 4).reshape(B * T, self.channels, H, W)  # 再折回 (B*T,C,H,W)
        h = self.out_norm(h)  # 输出前归一化
        h = F.silu(h)  # 激活
        h = self.out_conv(h)  # 输出卷积，回到 C_in 通道
        h = h.view(B, T, self.in_channels, H, W).permute(0, 2, 1, 3, 4)  # 恢复成 (B,C,T,H,W)
        return h  # 返回预测的噪声


@torch.no_grad()  # 重建阶段不需要梯度
def ddim_reconstruct(model: nn.Module, x_t: torch.Tensor, t_start: int, alphas_cumprod: torch.Tensor, num_steps: int = 25) -> torch.Tensor:  # 从固定噪声步开始做 DDIM 重建
    times = torch.linspace(t_start, 0, num_steps + 1, device=x_t.device).round().long()  # 时间表，包含起点和终点
    x = x_t  # 当前的带噪视频
    num_train_steps = alphas_cumprod.shape[0]  # 训练时的总扩散步数
    for i in range(num_steps):  # 每一步反向去噪
        t = times[i]  # 当前时刻
        t_next = times[i + 1]  # 下一个时刻
        t_cont = t.float().view(1).expand(x.shape[0]) / num_train_steps  # 连续时间，形状 (B,)
        eps = model(x, t_cont)  # 预测噪声
        a_t = alphas_cumprod[t]  # 当前 alpha_bar
        a_next = alphas_cumprod[t_next]  # 下一时刻 alpha_bar
        x0_hat = (x - (1.0 - a_t).sqrt() * eps) / a_t.sqrt()  # 预测干净视频
        x = a_next.sqrt() * x0_hat + (1.0 - a_next).sqrt() * eps  # DDIM 更新，eta 取 0
    return x  # 返回重建结果
