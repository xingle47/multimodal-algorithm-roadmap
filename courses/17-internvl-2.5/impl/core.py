"""A tiny InternVL 2.5 style multimodal preference optimization lab.

InternVL 2.5 studies model scaling, data scaling and test-time scaling, and
uses MPO (Multimodal Preference Optimization). This lab implements a simple
pairwise preference score: for each image, the correct caption should score
higher than a random wrong caption.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # 余弦相似度与 log-sigmoid


class ImageEncoder(nn.Module):  # 小型 CNN，输出全局图像向量
    def __init__(self, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 卷积 + 池化
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.BatchNorm2d(32),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(64),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(64, d_model, kernel_size=3, stride=1, padding=1),  # 8 -> 8
            nn.ReLU(inplace=True),  # 激活
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局平均池化
        )  # 结束网络

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        return self.net(images).flatten(1)  # (B,d_model)


class TextEncoder(nn.Module):  # 字符 embedding + 掩码平均池化
    def __init__(self, vocab_size: int, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 字符 embedding
        self.proj = nn.Sequential(  # 文本向量投影
            nn.Linear(d_model, d_model),  # 线性
            nn.GELU(),  # 非线性
            nn.Linear(d_model, d_model),  # 回到 d_model
        )  # 结束投影

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # (B,L)
        token_emb = self.embedding(input_ids)  # (B,L,D)
        mask = attention_mask.unsqueeze(-1)  # (B,L,1)
        pooled = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # 只平均有效 token
        return self.proj(pooled)  # (B,D)


class MiniMPO(nn.Module):  # 图像-文本偏好打分模型
    def __init__(self, vocab_size: int, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = ImageEncoder(d_model)  # 图像编码器
        self.text_encoder = TextEncoder(vocab_size, d_model)  # 文本编码器

    def score(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 计算图文相似度分数
        image_vec = self.image_encoder(images)  # (B,D)
        text_vec = self.text_encoder(input_ids, attention_mask)  # (B,D)
        return F.cosine_similarity(image_vec, text_vec, dim=-1)  # (B,) 余弦相似度


def mpo_loss(chosen_scores: torch.Tensor, rejected_scores: torch.Tensor, beta: float = 10.0) -> torch.Tensor:  # 偏好损失
    margin = beta * (chosen_scores - rejected_scores)  # 偏好差距
    return -F.logsigmoid(margin).mean()  # 让 chosen 分数高于 rejected
