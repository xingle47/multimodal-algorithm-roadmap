"""A tiny Flamingo style perceiver resampler + gated cross-attention.

Flamingo connects a frozen vision encoder and a frozen LLM with a Perceiver
Resampler and gated cross-attention layers whose gates start at zero. This
lab keeps those two pieces and uses CIFAR classification as the toy task.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class PatchEmbed(nn.Module):  # 8x8 patch 投影，得到 4x4=16 个视觉 token
    def __init__(self, d_model: int = 64, patch_size: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 32x32 -> 4x4

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,D,4,4)
        return tokens.flatten(2).transpose(1, 2)  # (B,16,D)


class PerceiverResampler(nn.Module):  # 把 16 个视觉 token 压成 4 个 query
    def __init__(self, num_queries: int = 4, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.query = nn.Parameter(torch.zeros(1, num_queries, d_model))  # 可学习 query
        nn.init.trunc_normal_(self.query, std=0.02)  # 初始化
        self.ln_q = nn.LayerNorm(d_model)  # query 归一化
        self.ln_kv = nn.LayerNorm(d_model)  # 视觉 token 归一化
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # 交叉注意力
        self.ln_out = nn.LayerNorm(d_model)  # 输出归一化
        self.proj = nn.Linear(d_model, d_model)  # 输出投影

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:  # visual_tokens: (B,16,D)
        B = visual_tokens.size(0)  # batch 大小
        q = self.ln_q(self.query.expand(B, -1, -1))  # (B,4,D)
        kv = self.ln_kv(visual_tokens)  # (B,16,D)
        out, _ = self.attn(q, kv, kv, need_weights=False)  # query 阅读 16 个视觉 token
        return self.proj(self.ln_out(out))  # (B,4,D)


class TextEncoder(nn.Module):  # 字符 embedding + 位置 embedding
    def __init__(self, vocab_size: int, d_model: int = 64, max_len: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 字符 embedding
        self.position = nn.Embedding(max_len, d_model)  # 位置 embedding

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:  # (B,L)
        B, L = input_ids.shape  # 形状
        positions = torch.arange(L, device=input_ids.device)  # 0..L-1
        return self.embedding(input_ids) + self.position(positions).unsqueeze(0)  # (B,L,D)


class GatedCrossAttention(nn.Module):  # 门控交叉注意力
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # 文本看图像
        self.norm_q = nn.LayerNorm(d_model)  # 文本 query 归一化
        self.norm_kv = nn.LayerNorm(d_model)  # 视觉 key/value 归一化
        self.gate = nn.Parameter(torch.zeros(d_model))  # Flamingo 风格 gate，初始化为 0

    def forward(self, text_tokens: torch.Tensor, visual_tokens: torch.Tensor) -> torch.Tensor:  # (B,L,D), (B,4,D)
        q = self.norm_q(text_tokens)  # 归一化文本
        kv = self.norm_kv(visual_tokens)  # 归一化视觉
        out, _ = self.attn(q, kv, kv, need_weights=False)  # 文本从视觉取信息
        return text_tokens + torch.tanh(self.gate) * out  # 门控残差：tanh(0)=0 时关闭视觉通路


class MiniFlamingo(nn.Module):  # 16 个视觉 token -> 4 个 query -> 门控交叉注意力
    def __init__(self, vocab_size: int, num_classes: int = 10, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 16 个视觉 token
        self.resampler = PerceiverResampler(num_queries=4, d_model=d_model)  # 16 -> 4
        self.text_encoder = TextEncoder(vocab_size, d_model)  # prompt 文本
        self.cross_attn = GatedCrossAttention(d_model)  # 门控交叉注意力
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 前向
        visual_tokens = self.patch_embed(images)  # (B,16,D)
        visual_tokens = self.resampler(visual_tokens)  # (B,4,D)
        text_tokens = self.text_encoder(input_ids)  # (B,L,D)
        text_tokens = self.cross_attn(text_tokens, visual_tokens)  # (B,L,D)
        mask = attention_mask.unsqueeze(-1)  # (B,L,1)
        pooled = (text_tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # 只平均有效文本 token
        return self.head(self.norm(pooled))  # (B,num_classes)
