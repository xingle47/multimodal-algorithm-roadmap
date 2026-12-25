"""A tiny MiniCPM-V style perceiver resampler.

MiniCPM-V compresses a large number of visual tokens into a fixed number of
learned queries using a resampler. This lab follows the official resampler's
structure at a small scale and compares 4, 16 and 64 query tokens.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 计算位置频率
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


def sincos_2d(height: int, width: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:  # 2D sin/cos 位置编码
    ys = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)  # 行坐标
    xs = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)  # 列坐标
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H,W)
    grid_y = grid_y.reshape(-1)  # (N,)
    grid_x = grid_x.reshape(-1)  # (N,)
    half = d_model // 2  # 行/列各一半
    omega = torch.exp(  # 频率
        torch.arange(0, half, 2, device=device, dtype=dtype) * (-math.log(10000.0) / half)  # 1/10000^(i/half)
    )  # 结束频率
    y_angles = grid_y.unsqueeze(-1) * omega  # (N,half/2)
    x_angles = grid_x.unsqueeze(-1) * omega  # (N,half/2)
    y_pe = torch.zeros((grid_y.numel(), half), device=device, dtype=dtype)  # 行位置
    x_pe = torch.zeros((grid_x.numel(), half), device=device, dtype=dtype)  # 列位置
    y_pe[:, 0::2] = torch.sin(y_angles)  # 行 sin
    y_pe[:, 1::2] = torch.cos(y_angles)  # 行 cos
    x_pe[:, 0::2] = torch.sin(x_angles)  # 列 sin
    x_pe[:, 1::2] = torch.cos(x_angles)  # 列 cos
    return torch.cat([y_pe, x_pe], dim=-1)  # (N,D)


class PatchEmbed(nn.Module):  # 4x4 patch 投影
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 32x32 -> 8x8

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,D,8,8)
        return tokens.flatten(2).transpose(1, 2)  # (B,64,D)


class PerceiverResampler(nn.Module):  # 用固定数量的 learnable queries 压缩视觉 token
    def __init__(self, grid_size: int = 4, d_model: int = 64, n_heads: int = 4, image_grid_size: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.num_queries = grid_size ** 2  # query 数量
        self.d_model = d_model  # 维度
        self.query = nn.Parameter(torch.zeros(self.num_queries, d_model))  # 可学习 query
        nn.init.trunc_normal_(self.query, std=0.02)  # 初始化
        q_pos = sincos_2d(grid_size, grid_size, d_model, torch.device("cpu"), torch.float32)  # query 的位置
        k_pos = sincos_2d(image_grid_size, image_grid_size, d_model, torch.device("cpu"), torch.float32)  # 图像 token 的位置
        self.register_buffer("query_pos", q_pos)  # 注册 query 位置
        self.register_buffer("image_pos", k_pos)  # 注册图像位置
        self.ln_q = nn.LayerNorm(d_model)  # query 归一化
        self.ln_kv = nn.LayerNorm(d_model)  # 图像 token 归一化
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # query 看图像 token
        self.ln_post = nn.LayerNorm(d_model)  # 输出归一化
        self.proj = nn.Parameter(  # 输出投影矩阵
            (d_model ** -0.5) * torch.randn(d_model, d_model)  # 与官方 resampler 类似的无 bias 投影
        )  # 结束 proj

    def forward(self, image_tokens: torch.Tensor) -> torch.Tensor:  # image_tokens: (B,64,D)
        B = image_tokens.size(0)  # batch 大小
        kv = image_tokens + self.image_pos.unsqueeze(0)  # 给图像 token 加位置
        q = self.query + self.query_pos  # (Q,D)
        q = self.ln_q(q).unsqueeze(0).expand(B, -1, -1)  # (B,Q,D)
        kv = self.ln_kv(kv)  # 归一化图像 token
        out, _ = self.attn(q, kv, kv, need_weights=False)  # 交叉注意力压缩
        out = self.ln_post(out)  # 输出归一化
        return out @ self.proj  # (B,Q,D)


class MiniCPMV(nn.Module):  # PatchEmbed + PerceiverResampler + 分类头
    def __init__(self, num_classes: int = 10, grid_size: int = 4, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 图像 token
        self.resampler = PerceiverResampler(grid_size, d_model, n_heads)  # 视觉 token 压缩器
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        image_tokens = self.patch_embed(images)  # (B,64,D)
        queries = self.resampler(image_tokens)  # (B,Q,D)
        pooled = queries.mean(dim=1)  # 所有 query 平均
        return self.head(self.norm(pooled))  # (B,num_classes)
