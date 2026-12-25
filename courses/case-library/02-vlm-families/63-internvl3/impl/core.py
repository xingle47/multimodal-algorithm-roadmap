"""A tiny InternVL3 style variable visual position encoding model.

V2PE uses flexible visual position intervals so the same model can handle
images with different patch grids. This lab implements a continuous normalised
2D sinusoidal encoding that works for 4x4 and 8x8 token grids.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 计算频率
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class PatchEmbed(nn.Module):  # 4x4 patch 投影，支持多种输入分辨率
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # patch 投影
        self.patch_size = patch_size  # 保存 patch 大小

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,H,W)
        tokens = self.proj(images)  # (B,D,H/4,W/4)
        return tokens.flatten(2).transpose(1, 2)  # (B,N,D)


class Variable2DPosition(nn.Module):  # 连续归一化 2D 位置编码
    def __init__(self, d_model: int = 64, base: float = 10000.0) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert d_model % 4 == 0, "d_model 需要能被 4 整除"  # 行/列各占用一半维度
        self.d_model = d_model  # 隐藏维度
        self.base = base  # 频率底数
        self.pos_scale = nn.Parameter(torch.tensor(1.0))  # 可学习的全局位置尺度

    def forward(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:  # 为 HxW 网格生成位置编码
        ys = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)  # 行坐标归一化到 [0,1]
        xs = torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)  # 列坐标归一化到 [0,1]
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H,W)
        grid_y = grid_y.reshape(-1)  # (N,)
        grid_x = grid_x.reshape(-1)  # (N,)
        half = self.d_model // 2  # 一半维度编码行，一半编码列
        omega = torch.exp(  # 不同频率
            torch.arange(0, half, 2, device=device, dtype=dtype) * (-math.log(self.base) / half)  # 1/base^(i/half)
        )  # 结束频率
        y_angles = grid_y.unsqueeze(-1) * omega * self.pos_scale  # (N,half/2)
        x_angles = grid_x.unsqueeze(-1) * omega * self.pos_scale  # (N,half/2)
        y_pe = torch.zeros((grid_y.numel(), half), device=device, dtype=dtype)  # 行位置
        x_pe = torch.zeros((grid_x.numel(), half), device=device, dtype=dtype)  # 列位置
        y_pe[:, 0::2] = torch.sin(y_angles)  # 偶数维 sin
        y_pe[:, 1::2] = torch.cos(y_angles)  # 奇数维 cos
        x_pe[:, 0::2] = torch.sin(x_angles)  # 偶数维 sin
        x_pe[:, 1::2] = torch.cos(x_angles)  # 奇数维 cos
        return torch.cat([y_pe, x_pe], dim=-1).unsqueeze(0)  # (1,N,D)


class MiniInternVL3(nn.Module):  # 多分辨率 V2PE 视觉 Transformer
    def __init__(self, num_classes: int = 10, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 图像 token
        self.pos_encoder = Variable2DPosition(d_model)  # V2PE 风格位置编码
        self.blocks = nn.ModuleList(  # Transformer 层
            [  # 列表开始
                nn.TransformerEncoderLayer(  # 标准 encoder layer
                    d_model=d_model,  # 宽度
                    nhead=n_heads,  # 头数
                    dim_feedforward=d_model * 2,  # FFN 宽度
                    dropout=0.1,  # dropout
                    activation="gelu",  # 激活
                    batch_first=True,  # (B,N,D)
                    norm_first=True,  # pre-norm
                )  # 结束 encoder layer
                for _ in range(n_layers)  # n_layers 层
            ]  # 列表结束
        )  # 结束 ModuleList
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,H,W)
        tokens = self.patch_embed(images)  # (B,N,D)
        H = images.size(2) // self.patch_embed.patch_size  # patch 网格高
        W = images.size(3) // self.patch_embed.patch_size  # patch 网格宽
        pos = self.pos_encoder(H, W, tokens.device, tokens.dtype)  # (1,N,D)
        tokens = tokens + pos  # 注入位置
        for block in self.blocks:  # 逐层编码
            tokens = block(tokens)  # (B,N,D)
        pooled = tokens.mean(dim=1)  # 平均池化
        return self.head(self.norm(pooled))  # (B,num_classes)
