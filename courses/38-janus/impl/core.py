"""A tiny Janus style decoupled-encoder model.

Janus uses separate visual paths for understanding and generation and lets
both token streams go through one shared Transformer. This lab uses a semantic
path for classification and a reconstruction path for image generation, then
verifies that both encoders and the shared Transformer receive gradients.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class UnderstandingEncoder(nn.Module):  # 理解路径：语义视觉编码器
    def __init__(self, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=4, stride=4)  # 32x32 -> 8x8
        self.norm = nn.LayerNorm(d_model)  # 归一化

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,D,8,8)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B,64,D)
        return self.norm(tokens)  # 语义 token


class GenerationEncoder(nn.Module):  # 生成路径：重建视觉编码器
    def __init__(self, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 独立于理解路径的卷积编码器
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.BatchNorm2d(32),  # BN
            nn.GELU(),  # 激活
            nn.Conv2d(32, d_model, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(d_model),  # BN
            nn.GELU(),  # 激活
        )  # 结束网络
        self.norm = nn.LayerNorm(d_model)  # 归一化

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.net(images)  # (B,D,8,8)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B,64,D)
        return self.norm(tokens)  # 生成 token


class GenerationDecoder(nn.Module):  # 把生成 token 解码回图像
    def __init__(self, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.d_model = d_model  # token 维度
        self.net = nn.Sequential(  # 反卷积解码
            nn.ConvTranspose2d(d_model, 32, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.GELU(),  # 激活
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),  # 16 -> 32
        )  # 结束解码器

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # tokens: (B,64,D)
        B = tokens.size(0)  # batch 大小
        x = tokens.transpose(1, 2).reshape(B, self.d_model, 8, 8)  # (B,D,8,8)
        return self.net(x)  # (B,3,32,32)


class MiniJanus(nn.Module):  # 双编码器 + 共享 Transformer
    def __init__(self, d_model: int = 64, n_heads: int = 4, n_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.understanding_encoder = UnderstandingEncoder(d_model)  # 理解编码器
        self.generation_encoder = GenerationEncoder(d_model)  # 生成编码器
        self.type_embedding = nn.Embedding(2, d_model)  # 分支类型 embedding
        self.pos_embedding = nn.Embedding(128, d_model)  # 共享位置 embedding
        self.blocks = nn.ModuleList([  # 共享 Transformer blocks
            nn.TransformerEncoderLayer(  # 一层编码器
                d_model=d_model,  # 宽度
                nhead=n_heads,  # 头数
                dim_feedforward=d_model * 2,  # FFN 宽度
                dropout=0.1,  # dropout
                activation="gelu",  # 激活
                batch_first=True,  # (B,S,D)
                norm_first=True,  # pre-norm
            )  # 结束层
            for _ in range(n_layers)  # n_layers 层
        ])  # 结束 blocks
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.cls_head = nn.Linear(d_model, 10)  # 理解分支分类头
        self.generation_decoder = GenerationDecoder(d_model)  # 生成分支解码器

    def forward(self, images: torch.Tensor):  # 返回分类 logits、重建图和中间 token
        u_tokens = self.understanding_encoder(images)  # (B,64,D)
        g_tokens = self.generation_encoder(images)  # (B,64,D)
        B = images.size(0)  # batch 大小
        type_ids = torch.cat(  # 两条分支的类型 id
            [torch.zeros(64, dtype=torch.long, device=images.device), torch.ones(64, dtype=torch.long, device=images.device)], dim=0  # 前 64 个类型 0，后 64 个类型 1
        )  # (128,)
        type_emb = self.type_embedding(type_ids).unsqueeze(0)  # (1,128,D)
        pos_emb = self.pos_embedding(torch.arange(128, device=images.device)).unsqueeze(0)  # (1,128,D)
        sequence = torch.cat([u_tokens, g_tokens], dim=1) + type_emb + pos_emb  # (B,128,D)
        for block in self.blocks:  # 共享 Transformer 跨两路 token 做注意力
            sequence = block(sequence)  # 前向
        sequence = self.norm(sequence)  # 归一化
        u_out = sequence[:, :64]  # 理解分支输出
        g_out = sequence[:, 64:]  # 生成分支输出
        class_logits = self.cls_head(u_out.mean(dim=1))  # 分类 logits
        reconstruction = self.generation_decoder(g_out)  # 重建图
        return class_logits, reconstruction, u_tokens, g_tokens, sequence  # 返回
