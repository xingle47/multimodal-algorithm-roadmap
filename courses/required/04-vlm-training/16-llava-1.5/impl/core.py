"""A tiny LLaVA-1.5 style MLP-projector experiment.

LLaVA-1.5 replaces the linear projector with a two-layer MLP and GELU.
The rest of the toy VLM is the same as lesson 08 so the projector is the
only changing variable.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class ImageEncoder(nn.Module):  # 与 08 课相同的 CNN 视觉编码器
    def __init__(self, feature_dim: int = 128) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 三层 stride-2 卷积
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.BatchNorm2d(32),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(64),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(64, feature_dim, kernel_size=3, stride=2, padding=1),  # 8 -> 4
            nn.BatchNorm2d(feature_dim),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局平均池化
        )  # 结束卷积网络
        self.feature_dim = feature_dim  # 通道数

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.net(images)  # (B,feature_dim,1,1)
        return torch.flatten(features, 1)  # (B,feature_dim)


class MLPProjector(nn.Module):  # LLaVA-1.5 的两层 MLP 连接器
    def __init__(self, in_dim: int = 128, hidden_dim: int = 256, out_dim: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 线性 -> GELU -> 线性
            nn.Linear(in_dim, hidden_dim),  # 升维
            nn.GELU(),  # LLaVA-1.5 使用的 GELU
            nn.Linear(hidden_dim, out_dim),  # 投影到 LLM 维度
        )  # 结束 MLP

    def forward(self, features: torch.Tensor) -> torch.Tensor:  # features: (B,in_dim)
        return self.net(features)  # (B,out_dim)


class MiniLLaVA15(nn.Module):  # 投影器 + 输出 token 表的最小 VLM（LLaVA-1.5 变体）
    def __init__(self, num_classes: int = 10, feature_dim: int = 128, llm_dim: int = 64, hidden_dim: int = 256) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = ImageEncoder(feature_dim)  # 视觉编码器
        self.projector = MLPProjector(feature_dim, hidden_dim, llm_dim)  # 两层 MLP projector
        self.output_embeddings = nn.Parameter(  # 10 个类别输出词向量
            torch.randn(num_classes, llm_dim) * 0.02  # 小方差初始化
        )  # 结束输出 embedding

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.image_encoder(images)  # (B,feature_dim)
        visual_tokens = self.projector(features)  # (B,llm_dim)
        logits = visual_tokens @ self.output_embeddings.T  # (B,num_classes)
        return logits  # 分类 logits
