"""A tiny Seed1.5-VL style native-resolution vision model with sparse MoE.

Seed1.5-VL uses a native-resolution SeedViT and a sparse MoE language model.
This lab keeps two ideas: arbitrary image aspect ratio through patch tokens,
and a top-2 sparse MoE layer whose experts are activated per token.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 计算位置频率
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # softmax 与激活


def sincos_2d(height: int, width: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:  # 归一化 2D 位置编码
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


class PatchEmbed(nn.Module):  # 4x4 卷积 patch 投影，支持任意 HxW
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 无重叠 patch

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,H,W)
        tokens = self.proj(images)  # (B,D,H/4,W/4)
        return tokens.flatten(2).transpose(1, 2)  # (B,N,D)


class SparseMoE(nn.Module):  # 每个 token 只激活 top_k 个专家
    def __init__(self, d_model: int = 64, hidden_dim: int = 128, num_experts: int = 4, top_k: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.num_experts = num_experts  # 专家数
        self.top_k = top_k  # 每个 token 激活的专家数
        self.router = nn.Linear(d_model, num_experts)  # 路由网络
        self.experts = nn.ModuleList(  # 多个独立 MLP 专家
            [  # 列表开始
                nn.Sequential(  # 一个专家
                    nn.Linear(d_model, hidden_dim),  # 升维
                    nn.GELU(),  # 激活
                    nn.Linear(hidden_dim, d_model),  # 降维
                )  # 结束专家
                for _ in range(num_experts)  # 创建 num_experts 个
            ]  # 列表结束
        )  # 结束 ModuleList

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,N,D)
        B, N, D = x.shape  # 解包
        flat = x.reshape(-1, D)  # (B*N,D)
        probs = F.softmax(self.router(flat), dim=-1)  # 每个 token 的专家概率
        top_values, top_indices = torch.topk(probs, self.top_k, dim=-1)  # top-k 专家
        top_values = top_values / top_values.sum(dim=-1, keepdim=True)  # 归一化权重
        out = torch.zeros_like(flat)  # 输出累加器
        for slot in range(self.top_k):  # 遍历 top-k 槽位
            gate = top_values[:, slot]  # (M,)
            expert_id = top_indices[:, slot]  # (M,)
            for expert_idx in range(self.num_experts):  # 遍历专家
                mask = expert_id == expert_idx  # 当前专家负责的 token
                if mask.any():  # 有 token 才计算
                    selected = flat[mask]  # 选中 token
                    out[mask] += gate[mask].unsqueeze(-1) * self.experts[expert_idx](selected)  # 该专家贡献按 gate 加权
        return out.view(B, N, D)  # (B,N,D)


class MiniSeedVL(nn.Module):  # SeedViT 风格编码器 + SparseMoE + 分类头
    def __init__(self, num_classes: int = 10, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 图像 token
        self.blocks = nn.ModuleList(  # 2 层 Transformer
            [  # 列表开始
                nn.TransformerEncoderLayer(  # 标准 encoder layer
                    d_model=d_model,  # 宽度
                    nhead=n_heads,  # 头数
                    dim_feedforward=d_model * 2,  # FFN 宽度
                    dropout=0.1,  # dropout
                    activation="gelu",  # 激活
                    batch_first=True,  # (B,N,D)
                    norm_first=True,  # pre-norm
                )  # 结束 layer
                for _ in range(n_layers)  # n_layers 层
            ]  # 列表结束
        )  # 结束 ModuleList
        self.moe = SparseMoE(d_model, hidden_dim=d_model * 2, num_experts=4, top_k=2)  # 稀疏 MoE
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,H,W)
        tokens = self.patch_embed(images)  # (B,N,D)
        H = images.size(2) // 4  # patch 网格高
        W = images.size(3) // 4  # patch 网格宽
        pos = sincos_2d(H, W, tokens.size(2), tokens.device, tokens.dtype)  # (N,D)
        tokens = tokens + pos.unsqueeze(0)  # 注入位置
        for block in self.blocks:  # 逐层
            tokens = block(tokens)  # (B,N,D)
        tokens = self.moe(tokens)  # 每个 token 激活 top-2 专家
        pooled = tokens.mean(dim=1)  # 平均池化
        return self.head(self.norm(pooled))  # (B,num_classes)
