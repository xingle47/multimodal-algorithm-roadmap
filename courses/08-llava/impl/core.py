"""A tiny LLaVA-style projector experiment.

The real LLaVA maps CLIP visual features through a linear projection into the
embedding space of a Vicuna LLM. Here the LLM is replaced by a tiny output
token table so that the projector can be trained and measured on CIFAR-10.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class ImageEncoder(nn.Module):  # 小型 CNN，把图像变成全局视觉特征
    def __init__(self, feature_dim: int = 128) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 三层 stride-2 卷积，降到 4x4
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 32x32 -> 16x16
            nn.BatchNorm2d(32),  # 批归一化
            nn.ReLU(inplace=True),  # 非线性
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16x16 -> 8x8
            nn.BatchNorm2d(64),  # 批归一化
            nn.ReLU(inplace=True),  # 非线性
            nn.Conv2d(64, feature_dim, kernel_size=3, stride=2, padding=1),  # 8x8 -> 4x4
            nn.BatchNorm2d(feature_dim),  # 批归一化
            nn.ReLU(inplace=True),  # 非线性
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局平均池化到 1x1
        )  # 结束卷积网络
        self.feature_dim = feature_dim  # 保存特征维度

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.net(images)  # (B,feature_dim,1,1)
        return torch.flatten(features, 1)  # (B,feature_dim)


class LinearProjector(nn.Module):  # LLaVA 原始版本的线性连接器
    def __init__(self, in_dim: int = 128, out_dim: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Linear(in_dim, out_dim)  # 视觉特征 -> LLM 隐藏维度

    def forward(self, features: torch.Tensor) -> torch.Tensor:  # features: (B,in_dim)
        return self.proj(features)  # (B,out_dim)


class MiniLLaVA(nn.Module):  # 投影器 + 输出 token 表的最小 VLM
    def __init__(self, num_classes: int = 10, feature_dim: int = 128, llm_dim: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = ImageEncoder(feature_dim)  # 图像特征提取器
        self.projector = LinearProjector(feature_dim, llm_dim)  # 线性投影到“语言空间”
        self.output_embeddings = nn.Parameter(  # 10 个输出单词的 embedding，模拟 LLM 的输出词表和 head
            torch.randn(num_classes, llm_dim) * 0.02  # 小方差初始化
        )  # 结束输出 embedding

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.image_encoder(images)  # (B,feature_dim)
        visual_tokens = self.projector(features)  # (B,llm_dim)
        logits = visual_tokens @ self.output_embeddings.T  # (B,num_classes)：把图像 token 和输出词向量对齐
        return logits  # 分类 logits

    # 真实 LLaVA 的流程：图像特征 -> projector -> 作为前缀 token 送入 LLM -> LLM 生成文本。
    # 这里用 10 个 output embeddings 代替 LLM 的词表 head，只验证 projector 这一核心接口。
