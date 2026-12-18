"""A tiny Molmo style pointing head.

Molmo can output image coordinates instead of only text. This lab predicts a
single normalized (x, y) point either by direct regression or by classifying
a 16x16 grid cell. CIFAR-10 has no pointing annotation, so the target point is
the centroid of the top 10% brightest pixels of each image.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class ImageEncoder(nn.Module):  # 小型图像编码器
    def __init__(self, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 卷积网络
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.BatchNorm2d(32),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(64),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(64, d_model, kernel_size=3, stride=1, padding=1),  # 8 -> 8
            nn.ReLU(inplace=True),  # 激活
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局池化
        )  # 结束网络

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        return self.net(images).flatten(1)  # (B,d_model)


class PointingNet(nn.Module):  # 坐标回归或网格分类
    def __init__(self, mode: str = "reg", grid_size: int = 16, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert mode in ("reg", "grid"), "mode 必须是 reg 或 grid"  # 检查
        self.mode = mode  # 模式
        self.grid_size = grid_size  # 网格边长
        self.encoder = ImageEncoder(d_model)  # 图像编码器
        if mode == "reg":  # 归一化坐标回归
            self.reg_head = nn.Linear(d_model, 2)  # (x,y)
        else:  # 网格分类
            self.grid_head = nn.Linear(d_model, grid_size * grid_size)  # 256 个格子

    def forward(self, images: torch.Tensor):  # 前向
        feature = self.encoder(images)  # (B,D)
        if self.mode == "reg":  # 回归
            return torch.sigmoid(self.reg_head(feature))  # 归一化坐标 (B,2)
        return self.grid_head(feature)  # 网格 logits (B,256)

    def grid_to_coord(self, logits: torch.Tensor) -> torch.Tensor:  # 网格中心转坐标
        index = logits.argmax(dim=1)  # (B,)
        row = index // self.grid_size  # 行
        col = index % self.grid_size  # 列
        x = (col.float() + 0.5) / self.grid_size  # 格子中心 x
        y = (row.float() + 0.5) / self.grid_size  # 格子中心 y
        return torch.stack([x, y], dim=1)  # (B,2)
