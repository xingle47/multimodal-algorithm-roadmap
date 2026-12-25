"""A tiny Show-o style dual-head Transformer.

Show-o uses a single Transformer with text autoregression and image discrete
diffusion. This lab uses a shared token embedding, a shared Transformer with
an omni-attention mask, and two heads: an autoregressive text head and a
masked image-token reconstruction head.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class OmniBlock(nn.Module):  # 一个 Transformer block，接收自定义注意力 mask
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(d_model)  # pre-norm
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.1, batch_first=True)  # 多头注意力
        self.norm2 = nn.LayerNorm(d_model)  # FFN 前 norm
        self.mlp = nn.Sequential(  # 前馈
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP
        self.dropout = nn.Dropout(0.1)  # 残差 dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:  # x: (B,S,D)
        y = self.norm1(x)  # 归一化
        out, _ = self.attn(y, y, y, attn_mask=attn_mask, need_weights=False)  # 3D bool mask
        x = x + self.dropout(out)  # 注意力残差
        x = x + self.dropout(self.mlp(self.norm2(x)))  # FFN 残差
        return x  # 返回


class ShowODualHead(nn.Module):  # 自回归文本头 + 图像掩码重构头
    def __init__(self, text_vocab_size: int, image_vocab_size: int = 64, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, max_len: int = 80) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.text_vocab_size = text_vocab_size  # 文本词表大小
        self.image_vocab_size = image_vocab_size  # 图像 token 类别数
        self.image_offset = text_vocab_size  # 图像 token 在共享词表中的偏移
        self.n_heads = n_heads  # 头数
        self.token_embedding = nn.Embedding(text_vocab_size + image_vocab_size, d_model, padding_idx=0)  # 共享 token 表
        self.type_embedding = nn.Embedding(2, d_model)  # text/image 类型 embedding
        self.pos_embedding = nn.Embedding(max_len, d_model)  # 共享位置 embedding
        self.blocks = nn.ModuleList([OmniBlock(d_model, n_heads) for _ in range(n_layers)])  # Transformer blocks
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.text_head = nn.Linear(d_model, text_vocab_size)  # 文本下一 token 头
        self.image_head = nn.Linear(d_model, image_vocab_size)  # 掩码图像 token 头

    def _attn_mask(self, tokens: torch.Tensor, image_mask: torch.Tensor) -> torch.Tensor:  # 构造 omni-attention mask
        B, S = tokens.shape  # 序列形状
        pos = torch.arange(S, device=tokens.device)  # 位置
        qi = pos.view(1, S, 1)  # query 位置
        kj = pos.view(1, 1, S)  # key 位置
        img_q = image_mask.unsqueeze(2)  # (B,S,1)
        img_k = image_mask.unsqueeze(1)  # (B,1,S)
        text_q = ~img_q  # 文本 query
        text_k = ~img_k  # 文本 key
        allowed_text = img_k | (text_k & (kj <= qi))  # 文本：看所有图像 + 之前文本
        allowed_image = img_k | (text_k & (kj < qi))  # 图像：看所有图像 + 之前文本
        allowed = torch.where(img_q, allowed_image, allowed_text)  # 按 query 类型选择
        pad_keys = tokens.eq(0).unsqueeze(1)  # PAD 位置不可作为 key
        allowed = allowed & ~pad_keys  # 去掉 PAD key
        blocked = ~allowed  # PyTorch 约定 True 为禁止
        return blocked.unsqueeze(1).expand(B, self.n_heads, S, S).reshape(B * self.n_heads, S, S)  # 每头一份

    def forward(self, tokens: torch.Tensor, image_mask: torch.Tensor):  # tokens: (B,S)，image_mask: (B,S) bool
        B, S = tokens.shape  # 形状
        pos = torch.arange(S, device=tokens.device)  # 位置
        x = self.token_embedding(tokens) + self.type_embedding(image_mask.long()) + self.pos_embedding(pos).unsqueeze(0)  # 共享 token+type+pos
        mask = self._attn_mask(tokens, image_mask)  # 注意力掩码
        for block in self.blocks:  # 逐层
            x = block(x, mask)  # 前向
        x = self.norm(x)  # 输出归一化
        return self.text_head(x), self.image_head(x)  # 两个头的 logits
