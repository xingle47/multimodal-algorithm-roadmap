"""A tiny Cambrian-1 style Spatial Vision Aggregator (SVA).

Cambrian-1 introduces SVA to aggregate multi-scale visual features with
learnable queries and spatial position information. This lab uses two
patch-encoder streams (4x4 patches and 8x8 patches) and compresses the fused
tokens into 8 query tokens.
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
    half = d_model // 2  # 行/列各一半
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


class PatchEncoder(nn.Module):  # 指定 patch 大小的视觉流
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 32x32 -> (32/patch)^2
        self.patch_size = patch_size  # 保存 patch 大小

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,D,h,w)
        return tokens.flatten(2).transpose(1, 2)  # (B,N,D)


class SpatialVisionAggregator(nn.Module):  # 可学习 query + 多尺度 token 融合
    def __init__(self, d_model: int = 64, n_heads: int = 4, num_queries: int = 8, grid_h: int = 4, grid_w: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, d_model))  # 可学习 query
        nn.init.trunc_normal_(self.query_tokens, std=0.02)  # 初始化
        q_pos = sincos_2d(grid_h, grid_w, d_model, torch.device("cpu"), torch.float32)  # query 空间位置
        self.register_buffer("query_pos", q_pos)  # 注册位置
        self.q_norm = nn.LayerNorm(d_model)  # query 归一化
        self.kv_norm = nn.LayerNorm(d_model)  # 多尺度 token 归一化
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # query 看 80 个多尺度 token
        self.out_norm = nn.LayerNorm(d_model)  # FFN 前归一化
        self.mlp = nn.Sequential(  # 前馈
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # tokens: (B,80,D)
        B = tokens.size(0)  # batch 大小
        base_queries = self.query_tokens + self.query_pos  # (1,Q,D)
        q = self.q_norm(base_queries).expand(B, -1, -1)  # (B,Q,D)
        kv = self.kv_norm(tokens)  # (B,80,D)
        out, _ = self.attn(q, kv, kv, need_weights=False)  # query 聚合多尺度视觉 token
        queries = base_queries.expand(B, -1, -1) + out  # 残差
        queries = queries + self.mlp(self.out_norm(queries))  # FFN 残差
        return queries  # (B,Q,D)


class MiniCambrian(nn.Module):  # 两条视觉流 + SVA + 分类头
    def __init__(self, num_classes: int = 10, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.fine = PatchEncoder(d_model, patch_size=4)  # 4x4 patch -> 8x8 tokens
        self.coarse = PatchEncoder(d_model, patch_size=8)  # 8x8 patch -> 4x4 tokens
        self.level_embed = nn.Parameter(torch.zeros(2, 1, d_model))  # 两条流的层级 embedding
        fine_pos = sincos_2d(8, 8, d_model, torch.device("cpu"), torch.float32)  # 细粒度位置
        coarse_pos = sincos_2d(4, 4, d_model, torch.device("cpu"), torch.float32)  # 粗粒度位置
        self.register_buffer("fine_pos", fine_pos)  # 注册
        self.register_buffer("coarse_pos", coarse_pos)  # 注册
        self.sva = SpatialVisionAggregator(d_model, n_heads, num_queries=8)  # 空间聚合
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        fine = self.fine(images) + self.fine_pos.unsqueeze(0) + self.level_embed[0].unsqueeze(0)  # (B,64,D)
        coarse = self.coarse(images) + self.coarse_pos.unsqueeze(0) + self.level_embed[1].unsqueeze(0)  # (B,16,D)
        fused = torch.cat([fine, coarse], dim=1)  # (B,80,D)
        queries = self.sva(fused)  # (B,8,D)
        pooled = queries.mean(dim=1)  # 平均 8 个 query
        return self.head(self.norm(pooled))  # (B,num_classes)
