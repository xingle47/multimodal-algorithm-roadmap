"""A tiny ImageBind style three-modality shared embedding space.

ImageBind aligns images with several other modalities while using the image
as the anchor. This lab uses image, text and a synthetic audio-like feature
and trains only image-text and image-audio pairs; text-audio retrieval is an
emergent evaluation.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 初始化 logit_scale
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # 归一化与对比损失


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
        self.proj = nn.Sequential(  # 文本 MLP
            nn.Linear(d_model, d_model),  # 线性
            nn.GELU(),  # 激活
            nn.Linear(d_model, d_model),  # 回 d_model
        )  # 结束 MLP

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # (B,L)
        token_emb = self.embedding(input_ids)  # (B,L,D)
        mask = attention_mask.unsqueeze(-1)  # (B,L,1)
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # 有效 token 平均
        return self.proj(pooled)  # (B,D)


class AudioEncoder(nn.Module):  # 伪音频编码器
    def __init__(self, audio_dim: int = 32, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 单纯 MLP
            nn.Linear(audio_dim, d_model),  # 输入 32 维音频特征
            nn.GELU(),  # 激活
            nn.Linear(d_model, d_model),  # 输出 d_model
        )  # 结束 MLP

    def forward(self, audio: torch.Tensor) -> torch.Tensor:  # audio: (B,32)
        return self.net(audio)  # (B,D)


class MiniImageBind(nn.Module):  # 三种模态共享 64 维空间
    def __init__(self, vocab_size: int, audio_dim: int = 32, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = ImageEncoder(d_model)  # 图像编码器
        self.text_encoder = TextEncoder(vocab_size, d_model)  # 文本编码器
        self.audio_encoder = AudioEncoder(audio_dim, d_model)  # 音频编码器
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))  # 对比温度

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:  # 图像 embedding
        return F.normalize(self.image_encoder(images), dim=-1)  # L2 归一化

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 文本 embedding
        return F.normalize(self.text_encoder(input_ids, attention_mask), dim=-1)  # L2 归一化

    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:  # 音频 embedding
        return F.normalize(self.audio_encoder(audio), dim=-1)  # L2 归一化


def clip_loss(a: torch.Tensor, b: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:  # 对称对比损失
    B = a.size(0)  # batch 大小
    logits = logit_scale.exp() * (a @ b.T)  # (B,B)
    labels = torch.arange(B, device=a.device)  # 对角线正样本
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))  # 双向平均
