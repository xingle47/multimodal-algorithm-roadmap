"""A tiny InternVL-style scalable vision encoder + QLLaMA aligner.

InternVL studies scaling the vision encoder and aligning it with a language
model. This lab uses a configurable CNN width and a learned-query aligner,
then compares two vision widths on CIFAR-10.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class InternVisionEncoder(nn.Module):  # 宽度可配置的视觉编码器
    def __init__(self, width: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.width = width  # 基础宽度
        self.net = nn.Sequential(  # 三层卷积
            nn.Conv2d(3, width, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.BatchNorm2d(width),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(width, width * 2, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(width * 2),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(width * 2, width * 4, kernel_size=3, stride=1, padding=1),  # 8 -> 8
            nn.ReLU(inplace=True),  # 激活
        )  # 结束卷积
        self.out_dim = width * 4  # 输出通道数

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.net(images)  # (B,4*width,8,8)
        tokens = features.flatten(2).transpose(1, 2)  # (B,64,4*width)
        return tokens  # 64 个图像 token


class QLLaMAAligner(nn.Module):  # 可学习 query 通过自注意力/交叉注意力对齐视觉 token
    def __init__(self, d_model: int = 64, n_heads: int = 4, num_queries: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, d_model))  # 可学习 query
        nn.init.trunc_normal_(self.query_tokens, std=0.02)  # 初始化
        self.norm1 = nn.LayerNorm(d_model)  # 自注意力前归一化
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # query 之间交互
        self.norm2 = nn.LayerNorm(d_model)  # 交叉注意力前归一化
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # query 读图像
        self.norm3 = nn.LayerNorm(d_model)  # MLP 前归一化
        self.mlp = nn.Sequential(  # 前馈
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, image_tokens: torch.Tensor) -> torch.Tensor:  # image_tokens: (B,N,D)
        B = image_tokens.size(0)  # batch 大小
        queries = self.query_tokens.expand(B, -1, -1)  # (B,Q,D)
        q = self.norm1(queries)  # 归一化 query
        self_out, _ = self.self_attn(q, q, q, need_weights=False)  # query 自注意力
        queries = queries + self_out  # 残差
        q = self.norm2(queries)  # 归一化后的 query
        cross_out, _ = self.cross_attn(q, image_tokens, image_tokens, need_weights=False)  # query 看图像 token
        queries = queries + cross_out  # 残差
        queries = queries + self.mlp(self.norm3(queries))  # FFN 残差
        return queries  # (B,Q,D)


class MiniInternVL(nn.Module):  # 视觉编码器 + QLLaMA 对齐器 + 分类头
    def __init__(self, num_classes: int = 10, width: int = 32, n_heads: int = 4, num_queries: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = InternVisionEncoder(width)  # 可缩放视觉编码器
        self.aligner = QLLaMAAligner(width * 4, n_heads, num_queries)  # 视觉-语言对齐器
        self.norm = nn.LayerNorm(width * 4)  # 输出归一化
        self.head = nn.Linear(width * 4, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        image_tokens = self.image_encoder(images)  # (B,64,4*width)
        queries = self.aligner(image_tokens)  # (B,Q,4*width)
        pooled = queries.mean(dim=1)  # 平均 query
        pooled = self.norm(pooled)  # 归一化
        return self.head(pooled)  # (B,num_classes)
