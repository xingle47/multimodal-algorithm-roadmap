"""A tiny InternVL 1.5 style dynamic-tiling model.

InternVL 1.5 splits a high-resolution image into tiles, adds a thumbnail
view, and uses shared vision features. It also uses pixel shuffle to reduce
the number of visual tokens. This lab keeps those two ideas at CIFAR scale.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # 用于插值


class DynamicTiler(nn.Module):  # 按宽高比把图像切成若干 tile，并附一张缩略图
    def __init__(self) -> None:  # 构造函数
        super().__init__()  # 初始化父类

    def choose_grid(self, height: int, width: int) -> tuple[int, int]:  # 根据宽高比选择 tile 网格
        aspect = width / height  # 宽高比
        if aspect > 1.5:  # 宽图
            return 1, 2  # 横向两块
        if aspect < 1.0 / 1.5:  # 高图
            return 2, 1  # 纵向两块
        return 2, 2  # 接近正方形：2x2

    def forward(self, images: torch.Tensor):  # images: (B,3,H,W)
        B, C, H, W = images.shape  # 取形状
        rows, cols = self.choose_grid(H, W)  # 动态网格
        row_parts = torch.chunk(images, rows, dim=2)  # 按行切
        tiles = []  # 收集所有 tile
        for row_part in row_parts:  # 遍历行块
            for tile in torch.chunk(row_part, cols, dim=3):  # 按列切
                tiles.append(tile)  # 每个 tile 形状 (B,3,h,w)
        tiles = torch.cat(tiles, dim=0)  # (B*rows*cols,3,h,w)
        tile_h, tile_w = tiles.shape[2], tiles.shape[3]  # tile 的高度和宽度
        thumbnail = F.interpolate(  # 整图缩略图
            images, size=(tile_h, tile_w), mode="bilinear", align_corners=False  # 缩到 tile 分辨率
        )  # 结束插值
        packed = torch.cat([tiles, thumbnail], dim=0)  # 所有 tile + 缩略图
        return packed, rows * cols  # (B*(tiles+1),3,h,w) 和每图 tile 数


class TileEncoder(nn.Module):  # 共享视觉编码器 + pixel shuffle 压缩 token
    def __init__(self, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 两层 stride-2 卷积
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(32),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),  # 8 -> 4
            nn.BatchNorm2d(32),  # BN
            nn.ReLU(inplace=True),  # 激活
        )  # 结束卷积
        self.pixel_unshuffle = nn.PixelUnshuffle(2)  # 4x4x32 -> 2x2x128，token 数除以 4
        self.proj = nn.Linear(128, d_model)  # 压缩后的特征投影到 d_model

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (N,3,h,w)
        features = self.net(images)  # (N,32,h/4,w/4)
        features = self.pixel_unshuffle(features)  # (N,128,h/8,w/8)
        features = features.flatten(2).mean(dim=2)  # 对空间 token 做平均
        return self.proj(features)  # (N,d_model)


class MiniInternVL15(nn.Module):  # 动态 tile + 缩略图 + pixel shuffle 的最小模型
    def __init__(self, num_classes: int = 10, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.tiler = DynamicTiler()  # 动态切块
        self.tile_encoder = TileEncoder(d_model)  # 共享视觉编码器
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        packed, num_tiles = self.tiler(images)  # 打包 tile + 缩略图
        features = self.tile_encoder(packed)  # (B*(num_tiles+1),d_model)
        B = images.size(0)  # batch 大小
        features = features.view(num_tiles + 1, B, -1)  # 恢复“每张图一组”的结构
        pooled = features.mean(dim=0)  # 对 tile 和缩略图特征求平均
        return self.head(self.norm(pooled))  # (B,num_classes)
