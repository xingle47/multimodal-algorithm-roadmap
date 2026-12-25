"""A tiny Qwen-VL style position-aware vision-language adapter.

Qwen-VL adds 2D position information to image features and uses learned query
tokens with cross-attention to produce a compact set of visual tokens for the
LLM. This lab keeps that interface but replaces the LLM with a classifier.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 计算位置编码频率
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


def build_2d_sinusoidal(height: int, width: int, d_model: int) -> torch.Tensor:  # 生成 2D 正弦位置编码
    assert d_model % 2 == 0, "d_model 必须是偶数"  # 一半维度给行，一半给列
    ys = torch.arange(height).unsqueeze(1).expand(height, width)  # 行坐标
    xs = torch.arange(width).unsqueeze(0).expand(height, width)  # 列坐标
    positions = torch.stack([ys, xs], dim=-1).reshape(-1, 2).float()  # (N,2)
    pe = torch.zeros(positions.size(0), d_model)  # (N,D)
    half = d_model // 2  # 视觉 token 的每个空间维度使用一半维度
    omega = torch.exp(  # 不同频率
        torch.arange(0, half, 2, dtype=torch.float32) * (-math.log(10000.0) / half)  # 1/10000^(i/half)
    )  # 结束频率
    y = positions[:, 0:1] * omega  # 行坐标 * 频率
    x = positions[:, 1:2] * omega  # 列坐标 * 频率
    pe[:, 0:half:2] = torch.sin(y)  # 行坐标 sine
    pe[:, 1:half:2] = torch.cos(y)  # 行坐标 cosine
    pe[:, half::2] = torch.sin(x)  # 列坐标 sine
    pe[:, half + 1 :: 2] = torch.cos(x)  # 列坐标 cosine
    return pe.unsqueeze(0)  # (1,N,D)


class PatchEmbed(nn.Module):  # 4x4 patch 投影
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 32x32 -> 8x8

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,D,8,8)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B,64,D)
        return tokens  # 64 个图像 token


class PositionAwareAdapter(nn.Module):  # 可学习 query 对带位置图像 token 做交叉注意力
    def __init__(self, d_model: int = 64, n_heads: int = 4, num_queries: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, d_model))  # 可学习 query (1,Q,D)
        nn.init.trunc_normal_(self.query_tokens, std=0.02)  # 初始化
        self.q_norm = nn.LayerNorm(d_model)  # query 归一化
        self.kv_norm = nn.LayerNorm(d_model)  # 图像 token 归一化
        self.cross_attn = nn.MultiheadAttention(  # query 到图像 token 的交叉注意力
            embed_dim=d_model,  # 宽度
            num_heads=n_heads,  # 头数
            batch_first=True,  # 输入 (B,Q,D)
        )  # 结束 cross_attn
        self.out_norm = nn.LayerNorm(d_model)  # FFN 前归一化
        self.mlp = nn.Sequential(  # 残差 FFN
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, image_tokens: torch.Tensor) -> torch.Tensor:  # image_tokens: (B,N,D)
        B = image_tokens.size(0)  # batch 大小
        queries = self.query_tokens.expand(B, -1, -1)  # (B,Q,D)
        q = self.q_norm(queries)  # 归一化 query
        kv = self.kv_norm(image_tokens)  # 归一化图像 token
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)  # Q 看图像 K/V
        queries = queries + attn_out  # 交叉注意力残差
        queries = queries + self.mlp(self.out_norm(queries))  # FFN 残差
        return queries  # (B,Q,D) 的视觉摘要


class MiniQwenVL(nn.Module):  # 位置感知 adapter + 分类头
    def __init__(self, num_classes: int = 10, d_model: int = 64, n_heads: int = 4, num_queries: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 图像 patch token
        self.register_buffer("pos_embed", build_2d_sinusoidal(8, 8, d_model), persistent=False)  # 固定的 2D 位置编码
        self.adapter = PositionAwareAdapter(d_model, n_heads, num_queries)  # 位置感知的视觉适配器
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        image_tokens = self.patch_embed(images)  # (B,64,D)
        image_tokens = image_tokens + self.pos_embed  # 注入 2D 位置信息
        queries = self.adapter(image_tokens)  # (B,Q,D)
        pooled = queries.mean(dim=1)  # 平均所有 query
        pooled = self.norm(pooled)  # 归一化
        return self.head(pooled)  # (B,num_classes)
