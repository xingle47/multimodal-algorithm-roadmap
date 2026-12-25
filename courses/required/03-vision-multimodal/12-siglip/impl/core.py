"""A tiny CLIP-style model with SigLIP sigmoid loss and CLIP softmax loss.

The encoders are shared between both losses so we can compare the two
objectives under exactly the same model and data batches.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 初始化 logit_scale
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # 归一化 / 损失


class ImageEncoder(nn.Module):  # 图像编码器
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


class TextEncoder(nn.Module):  # 字符级文本编码器
    def __init__(self, vocab_size: int, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 字符 embedding
        self.proj = nn.Sequential(  # 文本投影
            nn.Linear(d_model, d_model),  # 线性
            nn.GELU(),  # 激活
            nn.Linear(d_model, d_model),  # 回到 d_model
        )  # 结束 MLP

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # (B,L)
        token_emb = self.embedding(input_ids)  # (B,L,D)
        mask = attention_mask.unsqueeze(-1)  # (B,L,1)
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # 有效 token 平均
        return self.proj(pooled)  # (B,D)


class MiniCLIP(nn.Module):  # 共享的双塔编码器
    def __init__(self, vocab_size: int, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = ImageEncoder(d_model)  # 图像塔
        self.text_encoder = TextEncoder(vocab_size, d_model)  # 文本塔

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:  # 图像特征
        return F.normalize(self.image_encoder(images), dim=-1)  # L2 归一化

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 文本特征
        return F.normalize(self.text_encoder(input_ids, attention_mask), dim=-1)  # L2 归一化

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):  # 返回图文 embedding
        return self.encode_image(images), self.encode_text(input_ids, attention_mask)  # 两个 (B,D)


class SigmoidLoss(nn.Module):  # SigLIP 的逐对 sigmoid 损失
    def __init__(self) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))  # 温度
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))  # 可学习 bias

    def forward(self, image_emb: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:  # (B,D)
        B = image_emb.size(0)  # batch 大小
        similarity = image_emb @ text_emb.T  # (B,B)
        logits = self.logit_scale.exp() * similarity + self.logit_bias  # 温度 + bias
        labels = 2 * torch.eye(B, device=image_emb.device) - 1  # 对角 +1，其余 -1
        return -F.logsigmoid(labels * logits).mean()  # 逐对二分类平均


class SoftmaxLoss(nn.Module):  # CLIP 的对称 softmax/InfoNCE 损失
    def __init__(self) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))  # 温度

    def forward(self, image_emb: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:  # (B,D)
        B = image_emb.size(0)  # batch 大小
        logits = self.logit_scale.exp() * (image_emb @ text_emb.T)  # (B,B)
        labels = torch.arange(B, device=image_emb.device)  # 对角线标签
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))  # 对称平均
