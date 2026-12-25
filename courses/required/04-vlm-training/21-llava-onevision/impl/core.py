"""A tiny LLaVA-OneVision style AnyRes tiler and token model.

LLaVA-OneVision splits an image into a grid of high-resolution tiles plus a
global thumbnail, then concatenates their visual tokens. This lab implements
the tiling, token ordering and a small shared patch encoder.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # 插值


class AnyResTiler(nn.Module):  # 自动选择网格并进行 tile + thumbnail 切分
    def __init__(self, candidates=((1, 1), (1, 2), (2, 1), (2, 2))) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.candidates = candidates  # 候选网格

    def choose_grid(self, height: int, width: int):  # 按长宽比选网格
        aspect = width / height  # 宽高比
        return min(  # 选最接近长宽比的网格
            self.candidates,  # 候选
            key=lambda rc: (abs(rc[1] / rc[0] - aspect), -(rc[0] * rc[1])),  # 先比比例，再优先更多 tile
        )  # 结束 min

    def forward(self, images: torch.Tensor, grid=None):  # 返回 crops 和网格
        B, C, H, W = images.shape  # 解包
        rows, cols = grid if grid is not None else self.choose_grid(H, W)  # 使用指定网格或自动选择
        tiles = []  # 保存子图
        for row_part in torch.chunk(images, rows, dim=2):  # 行方向切分
            for tile in torch.chunk(row_part, cols, dim=3):  # 列方向切分
                tiles.append(tile)  # 每个 tile 形状 (B,3,h,w)
        tiles = torch.stack(tiles, dim=1)  # (B,T,3,h,w)
        tile_h, tile_w = tiles.shape[-2:]  # tile 大小
        thumbnail = F.interpolate(images, size=(tile_h, tile_w), mode="bilinear", align_corners=False)  # 全局缩略图
        crops = torch.cat([tiles, thumbnail.unsqueeze(1)], dim=1)  # (B,T+1,3,h,w)
        return crops, (rows, cols)  # 返回


class PatchEmbed(nn.Module):  # 每个 crop 共享的 patch encoder
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 共享卷积

    def forward(self, crops: torch.Tensor) -> torch.Tensor:  # crops: (M,3,h,w)
        tokens = self.proj(crops)  # (M,D,h/4,w/4)
        return tokens.flatten(2).transpose(1, 2)  # (M,N,D)


class MiniLLaVAOneVision(nn.Module):  # AnyRes + projector + 语言 Transformer
    def __init__(self, candidates=((1, 1), (1, 2), (2, 1), (2, 2)), d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.tiler = AnyResTiler(candidates)  # 切分器
        self.patch_embed = PatchEmbed(d_model, patch_size=4)  # 共享视觉编码
        self.projector = nn.Linear(d_model, d_model)  # 视觉→语言 projector
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))  # [CLS]
        nn.init.trunc_normal_(self.cls_token, std=0.02)  # 初始化
        max_tiles = max(rows * cols for rows, cols in candidates)  # 最大 tile 数
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + (max_tiles + 1) * 64, d_model))  # 最坏 token 上界
        nn.init.trunc_normal_(self.pos_embed, std=0.02)  # 初始化
        self.blocks = nn.ModuleList([  # 语言侧 Transformer
            nn.TransformerEncoderLayer(  # 一层 Transformer
                d_model=d_model,  # 宽度
                nhead=n_heads,  # 头数
                dim_feedforward=d_model * 2,  # FFN
                dropout=0.1,  # dropout
                activation="gelu",  # 激活
                batch_first=True,  # (B,S,D)
                norm_first=True,  # pre-norm
            )  # 结束层
            for _ in range(2)  # 两层
        ])  # 结束 blocks
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, 10)  # 10 类分类头
        self.d_model = d_model  # 保存宽度

    def token_count(self, crops: torch.Tensor):  # 统计每条图 token 数
        B, crops_count, C, h, w = crops.shape  # 解包
        per_crop = (h // 4) * (w // 4)  # 每个 crop 的 patch 数
        return crops_count, crops_count * per_crop  # crop 数、视觉 token 数

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        crops, _ = self.tiler(images)  # (B,num_crops,3,h,w)
        B, num_crops, C, h, w = crops.shape  # 解包
        features = self.patch_embed(crops.reshape(B * num_crops, C, h, w))  # (B*num_crops,N,D)
        N = features.size(1)  # 每个 crop 的 token 数
        features = features.view(B, num_crops, N, self.d_model).reshape(B, num_crops * N, self.d_model)  # (B,T*N,D)
        features = self.projector(features)  # projector 输出
        cls = self.cls_token.expand(B, -1, -1)  # [CLS]
        sequence = torch.cat([cls, features], dim=1)  # [CLS] + visual tokens
        sequence = sequence + self.pos_embed[:, : sequence.size(1)]  # 加位置编码
        for block in self.blocks:  # 语言 Transformer
            sequence = block(sequence)  # 前向
        return self.head(self.norm(sequence[:, 0]))  # CLS 分类
