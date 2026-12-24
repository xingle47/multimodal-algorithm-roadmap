"""A tiny Vision Transformer for the ViT lesson.

We keep the two pieces that define ViT:
1. turn an image into non-overlapping patch tokens with a convolution;
2. prepend a class token and run a small transformer encoder on the token sequence.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class PatchEmbedding(nn.Module):  # 把图像拆成 patch 并映射到 d_model 维
    def __init__(self, image_size: int = 32, patch_size: int = 4, in_channels: int = 3, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化 nn.Module
        assert image_size % patch_size == 0, "image_size 必须能被 patch_size 整除"  # 否则 patch 网格不是整数
        self.patch_size = patch_size  # 保存 patch 大小，便于说明
        self.grid = image_size // patch_size  # 每个方向有多少个 patch
        self.num_patches = self.grid * self.grid  # 总 token 数（不含 cls token）
        self.proj = nn.Conv2d(  # 用 stride=patch_size 的卷积实现无重叠 patch 投影
            in_channels,  # 输入通道数（RGB=3）
            d_model,  # 每个 patch 映射到 d_model 维
            kernel_size=patch_size,  # patch 大小作为卷积核大小
            stride=patch_size,  # 步幅等于 patch 大小，保证 patch 不重叠
        )  # 结束 Conv2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, H, W)
        x = self.proj(x)  # (B, d_model, grid, grid)
        x = x.flatten(2)  # 把 grid x grid 两个空间维合并成 N；得到 (B, d_model, N)
        x = x.transpose(1, 2)  # 交换通道和 token 维，得到 (B, N, d_model)
        return x  # 输出每个 patch 的向量


class ViTBlock(nn.Module):  # 一个最小 Transformer encoder block（pre-norm）
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(d_model)  # 注意力前的 LayerNorm
        self.attn = nn.MultiheadAttention(  # 使用 PyTorch 自带的多头注意力，聚焦 ViT 的结构而不是重复实现 attention
            embed_dim=d_model,  # 输入/输出维度
            num_heads=n_heads,  # 头数
            dropout=dropout,  # attention 内部 dropout
            batch_first=True,  # 输入形状 (B, T, C)，而不是 (T, B, C)
        )  # 结束 MultiheadAttention
        self.dropout = nn.Dropout(dropout)  # 残差分支的 dropout
        self.norm2 = nn.LayerNorm(d_model)  # FFN 前的 LayerNorm
        hidden = int(d_model * mlp_ratio)  # FFN 隐藏层宽度
        self.mlp = nn.Sequential(  # 逐位置的两层 MLP
            nn.Linear(d_model, hidden),  # 升维
            nn.GELU(),  # 非线性
            nn.Linear(hidden, d_model),  # 降维回 d_model
            nn.Dropout(dropout),  # 输出 dropout
        )  # 结束 Sequential

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, N, C)
        h = self.norm1(x)  # pre-norm：先归一化，再送入注意力
        attn_out, _ = self.attn(h, h, h, need_weights=False)  # query/key/value 都是 h；need_weights=False 不返回注意力矩阵
        x = x + self.dropout(attn_out)  # 残差连接
        x = x + self.mlp(self.norm2(x))  # 第二个残差连接
        return x  # 形状仍是 (B, N, C)


class MiniViT(nn.Module):  # 用于 CIFAR 小图的最小 ViT
    def __init__(  # 构造函数
        self,  # 当前实例
        image_size: int = 32,  # 输入图片边长
        patch_size: int = 4,  # patch 边长
        in_channels: int = 3,  # 输入通道
        d_model: int = 64,  # 模型宽度
        n_heads: int = 4,  # 头数
        n_layers: int = 2,  # encoder block 层数
        mlp_ratio: float = 2.0,  # FFN 扩张倍率
        dropout: float = 0.0,  # dropout
        num_classes: int = 10,  # 分类类别数
    ) -> None:  # 无返回值
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, d_model)  # 图像 -> 序列
        n_tokens = self.patch_embed.num_patches + 1  # 加上 cls token 的 token 总数
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))  # 可学习的 [CLS] token；nn.Parameter 会自动注册为参数
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, d_model))  # 可学习的位置编码，每个 token 一个向量
        nn.init.trunc_normal_(self.cls_token, std=0.02)  # 用小方差正态初始化，避免一开始数值过大
        nn.init.trunc_normal_(self.pos_embed, std=0.02)  # 位置编码同样初始化
        self.pos_drop = nn.Dropout(dropout)  # 输入序列的 dropout
        self.blocks = nn.ModuleList(  # 堆叠多个 ViTBlock
            [ViTBlock(d_model, n_heads, mlp_ratio, dropout) for _ in range(n_layers)]  # 列表推导式创建 n_layers 个 block
        )  # 结束 ModuleList
        self.norm = nn.LayerNorm(d_model)  # 最后归一化
        self.head = nn.Linear(d_model, num_classes)  # 用 cls token 进行分类

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 3, 32, 32)
        x = self.patch_embed(x)  # (B, N, d_model)
        B = x.size(0)  # 当前 batch 大小
        cls = self.cls_token.expand(B, -1, -1)  # 把 (1,1,C) 扩展成 (B,1,C)；expand 不实际复制内存
        x = torch.cat([cls, x], dim=1)  # 把 cls token 拼到序列最前面，得到 (B, N+1, C)
        x = x + self.pos_embed  # 加上位置编码；广播到每个样本
        x = self.pos_drop(x)  # 输入 dropout
        for block in self.blocks:  # 逐层编码
            x = block(x)  # 每个 block 做 attention + MLP 和残差
        x = self.norm(x)  # 最终归一化
        return self.head(x[:, 0])  # 只取 cls token 位置 (第 0 个 token) 做分类，输出 (B, num_classes)
