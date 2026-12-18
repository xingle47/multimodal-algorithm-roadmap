"""A tiny MiniCPM-V 4.5 style 3D-Resampler.

MiniCPM-V 4.5 compresses multiple video frames into a small set of tokens with
a unified 3D-Resampler. This lab adds temporal embeddings to frame patch
tokens and lets learnable queries attend over the whole time-space sequence.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 计算位置频率
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


def sincos_2d(height: int, width: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:  # 2D sincos 位置
    ys = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)  # 行坐标
    xs = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)  # 列坐标
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H,W)
    grid_y = grid_y.reshape(-1)  # (N,)
    grid_x = grid_x.reshape(-1)  # (N,)
    half = d_model // 2  # 行/列各一半维度
    omega = torch.exp(torch.arange(0, half, 2, device=device, dtype=dtype) * (-math.log(10000.0) / half))  # 频率
    y_angles = grid_y.unsqueeze(-1) * omega  # (N,half/2)
    x_angles = grid_x.unsqueeze(-1) * omega  # (N,half/2)
    y_pe = torch.zeros((grid_y.numel(), half), device=device, dtype=dtype)  # 行位置
    x_pe = torch.zeros((grid_x.numel(), half), device=device, dtype=dtype)  # 列位置
    y_pe[:, 0::2] = torch.sin(y_angles)  # sin
    y_pe[:, 1::2] = torch.cos(y_angles)  # cos
    x_pe[:, 0::2] = torch.sin(x_angles)  # sin
    x_pe[:, 1::2] = torch.cos(x_angles)  # cos
    return torch.cat([y_pe, x_pe], dim=-1)  # (N,D)


class PatchEmbed(nn.Module):  # 逐帧 4x4 patch 投影
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 32x32 -> 8x8

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (N,3,32,32)
        tokens = self.proj(images)  # (N,D,8,8)
        return tokens.flatten(2).transpose(1, 2)  # (N,64,D)


class Resampler3D(nn.Module):  # 时间-空间联合 query 压缩
    def __init__(self, grid_size: int = 4, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.num_queries = grid_size ** 2  # query 数 Q
        self.query = nn.Parameter(torch.zeros(self.num_queries, d_model))  # 可学习 query
        nn.init.trunc_normal_(self.query, std=0.02)  # 初始化
        q_pos = sincos_2d(grid_size, grid_size, d_model, torch.device("cpu"), torch.float32)  # query 的 2D 位置
        self.register_buffer("query_pos", q_pos)  # 注册位置
        self.ln_q = nn.LayerNorm(d_model)  # query 归一化
        self.ln_kv = nn.LayerNorm(d_model)  # 时空 token 归一化
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # cross-attention
        self.ln_post = nn.LayerNorm(d_model)  # 输出归一化
        self.proj = nn.Parameter((d_model ** -0.5) * torch.randn(d_model, d_model))  # 输出投影

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # tokens: (B,T*64,D)
        B = tokens.size(0)  # batch 大小
        q = self.ln_q(self.query + self.query_pos).unsqueeze(0).expand(B, -1, -1)  # (B,Q,D)
        kv = self.ln_kv(tokens)  # 归一化时空 token
        out, _ = self.attn(q, kv, kv, need_weights=False)  # query 看所有帧的所有 patch
        out = self.ln_post(out)  # 归一化
        return out @ self.proj  # (B,Q,D)


class MiniCPMV45(nn.Module):  # 3D-Resampler + 分类头
    def __init__(self, num_classes: int = 10, grid_size: int = 4, d_model: int = 64, n_heads: int = 4, max_frames: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 逐帧 patch token
        spatial = sincos_2d(8, 8, d_model, torch.device("cpu"), torch.float32)  # 每帧 8x8 位置
        self.register_buffer("spatial_pos", spatial)  # 注册空间位置
        self.temporal_embed = nn.Embedding(max_frames, d_model)  # 帧位置编码
        self.resampler = Resampler3D(grid_size, d_model, n_heads)  # 时空重采样
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, videos: torch.Tensor) -> torch.Tensor:  # videos: (B,T,3,32,32)
        B, T, C, H, W = videos.shape  # 解包
        frames = videos.reshape(B * T, C, H, W)  # 展平时间维
        tokens = self.patch_embed(frames)  # (B*T,64,D)
        tokens = tokens.view(B, T, 64, -1)  # (B,T,64,D)
        tokens = tokens + self.spatial_pos.view(1, 1, 64, -1)  # 加空间位置
        times = torch.arange(T, device=videos.device)  # 帧编号
        tokens = tokens + self.temporal_embed(times).view(1, T, 1, -1)  # 加时间位置
        tokens = tokens.reshape(B, T * 64, -1)  # (B,T*64,D)
        queries = self.resampler(tokens)  # (B,Q,D)
        pooled = queries.mean(dim=1)  # 平均 query
        return self.head(self.norm(pooled))  # (B,num_classes)
