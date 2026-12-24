"""A tiny Qwen3-VL style DeepStack multi-layer feature fusion model.

Qwen3-VL injects visual features from several ViT depths into the language
model. This lab keeps the core idea at the visual side: take outputs from
multiple visual Transformer layers and fuse them before classification.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class PatchEmbed(nn.Module):  # 4x4 patch 投影
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 32x32 -> 8x8

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,D,8,8)
        return tokens.flatten(2).transpose(1, 2)  # (B,64,D)


class DeepStackFusion(nn.Module):  # 融合来自不同视觉深度的特征
    def __init__(self, d_model: int = 64, num_levels: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.projs = nn.ModuleList(  # 每层视觉特征一个线性投影
            [nn.Linear(d_model, d_model) for _ in range(num_levels)]  # 统一到同一 hidden 维度
        )  # 结束 ModuleList
        self.level_embed = nn.Parameter(torch.zeros(num_levels, 1, d_model))  # 每个深度的可学习标记
        self.norm = nn.LayerNorm(d_model)  # 融合后归一化

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:  # features: 每层 (B,N,D)
        fused = 0  # 融合结果的初值
        for level, feature in enumerate(features):  # 遍历每个视觉深度
            fused = fused + self.projs[level](feature) + self.level_embed[level]  # 投影 + 深度标记后相加
        return self.norm(fused)  # (B,N,D)


class MiniQwen3VL(nn.Module):  # DeepStack 风格视觉 Transformer + 分类头
    def __init__(self, num_classes: int = 10, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 图像 token
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, d_model))  # 可学习位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)  # 初始化
        self.blocks = nn.ModuleList(  # 视觉 Transformer 层
            [  # 列表开始
                nn.TransformerEncoderLayer(  # 每层一个 encoder block
                    d_model=d_model,  # 宽度
                    nhead=n_heads,  # 头数
                    dim_feedforward=d_model * 2,  # FFN 宽度
                    dropout=0.1,  # dropout
                    activation="gelu",  # 激活函数
                    batch_first=True,  # 输入 (B,N,D)
                    norm_first=True,  # pre-norm
                )  # 结束 encoder layer
                for _ in range(n_layers)  # n_layers 层
            ]  # 列表结束
        )  # 结束 ModuleList
        self.fusion = DeepStackFusion(d_model, num_levels=n_layers)  # 融合各层输出
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.patch_embed(images)  # (B,64,D)
        tokens = tokens + self.pos_embed  # 加位置编码
        features = []  # 保存每层输出
        for block in self.blocks:  # 逐层前向
            tokens = block(tokens)  # (B,64,D)
            features.append(tokens)  # 收集该深度特征
        fused = self.fusion(features)  # 深层特征融合
        pooled = fused.mean(dim=1)  # 平均池化
        return self.head(self.norm(pooled))  # (B,num_classes)
