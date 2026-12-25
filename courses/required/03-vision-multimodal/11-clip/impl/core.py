"""A small CLIP-style dual encoder for the CLIP lesson.

The key idea is contrastive alignment:
- the image encoder and text encoder both output unit-norm vectors;
- matched (image, text) pairs should have high cosine similarity;
- a learned logit scale controls how sharp the softmax is;
- the loss is symmetric over the image-to-text and text-to-image directions.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 用来把 1/0.07 变成 log 空间的可学习初值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # 使用 normalize/cross_entropy 等函数式接口


class ImageEncoder(nn.Module):  # 小型 CNN 图像编码器
    def __init__(self, embed_dim: int = 128) -> None:  # 构造函数
        super().__init__()  # 初始化 nn.Module
        self.backbone = nn.Sequential(  # 三层卷积 + 全局池化，适合 32×32 小图
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 32×32 -> 16×16
            nn.BatchNorm2d(32),  # 批归一化
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16×16 -> 8×8
            nn.BatchNorm2d(64),  # 归一化
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # 8×8 -> 4×4
            nn.BatchNorm2d(128),  # 归一化
            nn.ReLU(inplace=True),  # 激活
            nn.AdaptiveAvgPool2d((1, 1)),  # 对空间位置做全局平均
        )  # 结束 backbone
        self.proj = nn.Linear(128, embed_dim)  # 128 维特征映射到共享嵌入空间

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.backbone(images)  # (B,128,1,1)
        features = torch.flatten(features, 1)  # (B,128)
        return self.proj(features)  # (B,embed_dim)，尚未归一化


class TextEncoder(nn.Module):  # 字符级文本编码器，是真实 CLIP Transformer 的简化版
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128) -> None:  # 构造函数
        super().__init__()  # 初始化 nn.Module
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)  # 字符表；0 是 padding，不能参与平均
        self.mlp = nn.Sequential(  # 把字符向量池化后做两层投影
            nn.Linear(hidden_dim, hidden_dim),  # 第一层
            nn.GELU(),  # 平滑激活
            nn.Linear(hidden_dim, embed_dim),  # 输出与图像编码器相同的维度
        )  # 结束 MLP

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # (B,L) 的字符 id 和 0/1 mask
        embedded = self.embedding(input_ids)  # (B,L,hidden_dim)
        mask = attention_mask.unsqueeze(-1).float()  # (B,L,1)，转 float 便于乘法
        summed = (embedded * mask).sum(dim=1)  # 只累加真实字符，padding 被乘 0
        counts = mask.sum(dim=1).clamp(min=1.0)  # 真实字符数，clamp 防止全 pad 时除零
        pooled = summed / counts  # 平均池化，得到 (B,hidden_dim)
        return self.mlp(pooled)  # 输出 (B,embed_dim)，尚未归一化


class MiniCLIP(nn.Module):  # 图像-文本双塔对比模型
    def __init__(self, vocab_size: int, embed_dim: int = 128) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = ImageEncoder(embed_dim)  # 图像侧
        self.text_encoder = TextEncoder(vocab_size, embed_dim, hidden_dim=embed_dim)  # 文本侧
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))  # 可学习温度；初始温度约 0.07，log 后参与梯度
        self.embed_dim = embed_dim  # 保存嵌入维度

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:  # 返回归一化图像特征
        features = self.image_encoder(images)  # (B,embed_dim)
        return F.normalize(features, dim=-1)  # 每个样本的向量变成长度 1，方便点积就是余弦相似度

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 返回归一化文本特征
        features = self.text_encoder(input_ids, attention_mask)  # (B,embed_dim)
        return F.normalize(features, dim=-1)  # 同样单位化

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):  # 计算对称对比损失
        image_features = self.encode_image(images)  # (B,embed_dim)
        text_features = self.encode_text(input_ids, attention_mask)  # (B,embed_dim)
        scale = self.logit_scale.exp().clamp(max=100.0)  # exp 把 log 温度变回正数，再限制上界防数值爆炸
        logits = scale * (image_features @ text_features.T)  # (B,B) 相似度矩阵；对角线是匹配对
        labels = torch.arange(logits.size(0), device=logits.device)  # 对角线标签 0..B-1
        image_to_text = F.cross_entropy(logits, labels)  # 每张图在 B 段文本里找自己的配对
        text_to_image = F.cross_entropy(logits.T, labels)  # 每段文本在 B 张图里找自己的配对
        loss = (image_to_text + text_to_image) * 0.5  # 双向对称监督
        return loss, logits  # 返回 loss 和 logits 以便观察
