"""A tiny Kimi-VL style MoonViT with 2D rotary position encoding.

Kimi-VL's MoonViT supports native-resolution images with 2D RoPE. This lab
implements the 2D rotary attention and trains the same model on square and
non-square CIFAR inputs.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class PatchEmbed(nn.Module):  # 4x4 卷积 patch 投影
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 任意 HxW -> patch token

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,H,W)
        tokens = self.proj(images)  # (B,D,H/4,W/4)
        return tokens.flatten(2).transpose(1, 2)  # (B,N,D)


class RoPE2D(nn.Module):  # 行、列两段旋转位置编码
    def __init__(self, head_dim: int = 16, base: float = 10000.0) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert head_dim % 4 == 0, "head_dim 要能被 4 整除"  # 行/列各一半，各再分两半
        self.axis_dim = head_dim // 2  # 每个轴占用的维度
        self.base = base  # 频率底数

    def _rotate_axis(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:  # 对某一轴做 RoPE
        half = self.axis_dim // 2  # 旋转配对的前半/后半
        inv = 1.0 / (self.base ** (torch.arange(0, self.axis_dim, 2, device=x.device, dtype=x.dtype) / self.axis_dim))  # 频率
        angles = pos.to(x.dtype).unsqueeze(-1) * inv  # (B,N,axis_dim/2)
        emb = torch.cat([angles, angles], dim=-1)  # (B,N,axis_dim)
        cos = torch.cos(emb).unsqueeze(1)  # (B,1,N,axis_dim)
        sin = torch.sin(emb).unsqueeze(1)  # (B,1,N,axis_dim)
        rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)  # 前后半交换
        return x * cos + rotated * sin  # 旋转

    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):  # q/k: (B,H,N,D)
        q_row, q_col = torch.split(q, self.axis_dim, dim=-1)  # q 的行/列段
        k_row, k_col = torch.split(k, self.axis_dim, dim=-1)  # k 的行/列段
        q_row = self._rotate_axis(q_row, positions[..., 0])  # 行坐标旋转
        q_col = self._rotate_axis(q_col, positions[..., 1])  # 列坐标旋转
        k_row = self._rotate_axis(k_row, positions[..., 0])  # 行坐标旋转
        k_col = self._rotate_axis(k_col, positions[..., 1])  # 列坐标旋转
        return torch.cat([q_row, q_col], dim=-1), torch.cat([k_row, k_col], dim=-1)  # 拼回


class RoPE2DAttention(nn.Module):  # 使用 2D RoPE 的多头注意力
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.n_heads = n_heads  # 头数
        self.head_dim = d_model // n_heads  # 每个头维度
        self.scale = self.head_dim ** -0.5  # 缩放
        self.qkv = nn.Linear(d_model, d_model * 3)  # QKV 投影
        self.proj = nn.Linear(d_model, d_model)  # 输出投影
        self.rope = RoPE2D(self.head_dim)  # 2D RoPE

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:  # x: (B,N,C)
        B, N, C = x.shape  # 解包
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)  # (3,B,H,N,D)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 分离
        q, k = self.rope(q, k, positions)  # 旋转 Q/K
        attn = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)  # (B,H,N,N)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)  # 聚合
        return self.proj(out)  # 输出投影


class RoPE2DBlock(nn.Module):  # 注意力 + FFN 残差块
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(d_model)  # 注意力前归一化
        self.attn = RoPE2DAttention(d_model, n_heads)  # 2D RoPE 注意力
        self.norm2 = nn.LayerNorm(d_model)  # FFN 前归一化
        self.mlp = nn.Sequential(  # FFN
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:  # x: (B,N,C)
        x = x + self.attn(self.norm1(x), positions)  # 注意力残差
        x = x + self.mlp(self.norm2(x))  # FFN 残差
        return x  # (B,N,C)


class MiniKimiVL(nn.Module):  # MoonViT 风格 2D RoPE 视觉模型
    def __init__(self, num_classes: int = 10, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 图像 token
        self.blocks = nn.ModuleList([RoPE2DBlock(d_model, n_heads) for _ in range(n_layers)])  # n_layers 层
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,H,W)
        tokens = self.patch_embed(images)  # (B,N,D)
        H = images.size(2) // 4  # patch 网格高
        W = images.size(3) // 4  # patch 网格宽
        rows = torch.arange(H, device=images.device).repeat_interleave(W)  # 行坐标
        cols = torch.arange(W, device=images.device).repeat(H)  # 列坐标
        positions = torch.stack([rows, cols], dim=-1)  # (N,2)
        positions = positions.unsqueeze(0).expand(images.size(0), -1, -1)  # (B,N,2)
        for block in self.blocks:  # 逐层
            tokens = block(tokens, positions)  # 2D RoPE 注意力
        pooled = tokens.mean(dim=1)  # 平均池化
        return self.head(self.norm(pooled))  # (B,num_classes)
