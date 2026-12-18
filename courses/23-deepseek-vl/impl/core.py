"""A tiny DeepSeek-VL style hybrid vision encoder.

DeepSeek-VL uses a hybrid vision encoder (semantic and detail branches). This
lab implements a semantic low-resolution branch, a detail high-resolution
branch, and their concatenation for CIFAR classification.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # 用于下采样


class ConvBranch(nn.Module):  # 单个视觉分支
    def __init__(self, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 卷积编码器
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 下采样
            nn.BatchNorm2d(32),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 下采样
            nn.BatchNorm2d(64),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(64, d_model, kernel_size=3, stride=1, padding=1),  # 保持分辨率
            nn.ReLU(inplace=True),  # 激活
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局平均池化
        )  # 结束网络

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,H,W)
        return self.net(images).flatten(1)  # (B,d_model)


class HybridVisionEncoder(nn.Module):  # 语义低分辨率 + 细节高分辨率
    def __init__(self, mode: str = "hybrid", d_model: int = 64, low_res: int = 16) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert mode in ("semantic", "detail", "hybrid"), "未知 mode"  # 检查模式
        self.mode = mode  # 保存模式
        self.low_res = low_res  # 语义分支输入分辨率
        self.semantic = ConvBranch(d_model) if mode in ("semantic", "hybrid") else None  # 语义分支
        self.detail = ConvBranch(d_model) if mode in ("detail", "hybrid") else None  # 细节分支
        self.out_dim = d_model if mode != "hybrid" else d_model * 2  # 输出维度

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        low = F.interpolate(images, size=(self.low_res, self.low_res), mode="bilinear", align_corners=False)  # 低分辨率图
        if self.mode == "semantic":  # 只用语义分支
            return self.semantic(low)  # (B,d_model)
        if self.mode == "detail":  # 只用细节分支
            return self.detail(images)  # (B,d_model)
        semantic = self.semantic(low)  # 低分辨率语义特征
        detail = self.detail(images)  # 高分辨率细节特征
        return torch.cat([semantic, detail], dim=1)  # (B,2*d_model)


class MiniDeepSeekVL(nn.Module):  # 混合视觉编码器 + 分类头
    def __init__(self, num_classes: int = 10, d_model: int = 64, mode: str = "hybrid") -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.encoder = HybridVisionEncoder(mode, d_model)  # 视觉编码器
        self.head = nn.Sequential(  # 分类头
            nn.Linear(self.encoder.out_dim, d_model),  # 融合维度
            nn.GELU(),  # 非线性
            nn.Linear(d_model, num_classes),  # 输出 logits
        )  # 结束 head

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.encoder(images)  # 视觉特征
        return self.head(features)  # (B,num_classes)
