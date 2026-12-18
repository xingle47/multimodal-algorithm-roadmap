"""A tiny Prismatic-style configurable VLM for design-space ablations.

Prismatic VLMs study controllable choices: visual projector, visual token
budget, resolution, and language backbone. This lab holds the language
backbone fixed and varies the projector (linear / MLP) and the number of
visual tokens (4 / 16 / 64).
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 计算网格大小
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # 自适应池化


class PatchEmbed(nn.Module):  # 4x4 patch 投影，输出 64 个视觉 token
    def __init__(self, d_vision: int = 128, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_vision, kernel_size=patch_size, stride=patch_size)  # 32x32 -> 8x8

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,d_vision,8,8)
        return tokens.flatten(2).transpose(1, 2)  # (B,64,d_vision)


class TokenCompressor(nn.Module):  # 把 64 个视觉 token 自适应压到 K 个
    def __init__(self, target_tokens: int = 16, grid: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.target_tokens = target_tokens  # 目标 token 数
        self.grid = grid  # 原始 8x8 网格

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # tokens: (B,64,D)
        if self.target_tokens == 64:  # 64 个时不需要压缩
            return tokens  # 直接返回
        side = math.isqrt(self.target_tokens)  # 4->2, 16->4
        assert side * side == self.target_tokens, "target_tokens 必须是完全平方数"  # 检查
        B, N, D = tokens.shape  # 解包
        x = tokens.transpose(1, 2).view(B, D, self.grid, self.grid)  # (B,D,8,8)
        x = F.adaptive_avg_pool2d(x, (side, side))  # 自适应平均池化
        return x.flatten(2).transpose(1, 2)  # (B,K,D)


class LinearProjector(nn.Module):  # 线性 projector
    def __init__(self, in_dim: int = 128, out_dim: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Linear(in_dim, out_dim)  # 视觉维度 -> 语言维度

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,K,D_vis)
        return self.proj(x)  # (B,K,D_llm)


class MLPProjector(nn.Module):  # 两层 MLP projector
    def __init__(self, in_dim: int = 128, hidden_dim: int = 128, out_dim: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 两层 MLP
            nn.Linear(in_dim, hidden_dim),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(hidden_dim, out_dim),  # 输出语言维度
        )  # 结束 MLP

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,K,D_vis)
        return self.net(x)  # (B,K,D_llm)


class MiniVLM(nn.Module):  # 可配置 projector 与视觉 token 数的 VLM
    def __init__(self, vocab_size: int, projector_type: str = "linear", visual_tokens: int = 16, d_vision: int = 128, d_model: int = 64, max_text_len: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert projector_type in ("linear", "mlp"), "projector_type 必须是 linear 或 mlp"  # 检查
        self.patch_embed = PatchEmbed(d_vision)  # 视觉 token
        self.compressor = TokenCompressor(visual_tokens)  # token 压缩
        self.projector = LinearProjector(d_vision, d_model) if projector_type == "linear" else MLPProjector(d_vision, d_model, d_model)  # 可选 projector
        self.text_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 字符 prompt
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))  # 可学习 [CLS]
        nn.init.trunc_normal_(self.cls_token, std=0.02)  # 初始化
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 64 + max_text_len, d_model))  # 序列位置
        nn.init.trunc_normal_(self.pos_embed, std=0.02)  # 初始化
        self.blocks = nn.ModuleList(  # 固定语言骨干
            [  # 列表开始
                nn.TransformerEncoderLayer(  # 语言 Transformer 层
                    d_model=d_model,  # 宽度
                    nhead=4,  # 头数
                    dim_feedforward=d_model * 2,  # FFN 宽度
                    dropout=0.1,  # dropout
                    activation="gelu",  # 激活
                    batch_first=True,  # (B,S,D)
                    norm_first=True,  # pre-norm
                )  # 结束 layer
                for _ in range(2)  # 固定 2 层
            ]  # 列表结束
        )  # 结束 ModuleList
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, 10)  # CIFAR 10 类

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        visual = self.patch_embed(images)  # (B,64,128)
        visual = self.compressor(visual)  # (B,K,128)
        visual = self.projector(visual)  # (B,K,64)
        K = visual.size(1)  # 当前视觉 token 数
        text = self.text_embedding(input_ids)  # (B,L,64)
        cls = self.cls_token.expand(images.size(0), -1, -1)  # (B,1,64)
        sequence = torch.cat([cls, visual, text], dim=1)  # [CLS] + visual + prompt
        sequence = sequence + self.pos_embed[:, : sequence.size(1), :]  # 加位置
        padding = torch.cat(  # padding mask
            [torch.zeros((images.size(0), 1 + K), dtype=torch.bool, device=images.device), ~attention_mask.bool()],  # CLS/visual 不 pad，文本按 mask
            dim=1,  # 沿序列维
        )  # 结束 padding mask
        for block in self.blocks:  # 语言骨干
            sequence = block(sequence, src_key_padding_mask=padding)  # 前向
        return self.head(self.norm(sequence[:, 0]))  # 取 [CLS] 分类
