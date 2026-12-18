"""A tiny Idefics2 inspired fusion ablation.

Idefics2's recipe paper compares cross-attention fusion with a fully
autoregressive token-concatenation design. This lab implements both with the
same image/text encoders and compares frozen vs unfrozen vision encoders.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class PatchEmbed(nn.Module):  # 4x4 patch 投影
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 32x32 -> 8x8

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,D,8,8)
        return tokens.flatten(2).transpose(1, 2)  # (B,64,D)


class MiniIdefics2(nn.Module):  # cross-attention / token-concat 两种融合
    def __init__(self, vocab_size: int, fusion: str = "concat", d_model: int = 64, n_heads: int = 4, max_text_len: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert fusion in ("cross", "concat"), "fusion 必须是 cross 或 concat"  # 检查
        self.fusion = fusion  # 保存融合类型
        self.patch_embed = PatchEmbed(d_model)  # 图像 token
        self.text_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 字符 embedding
        self.text_pos = nn.Embedding(max_text_len, d_model)  # 文本位置
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, 10)  # 10 类分类头
        if fusion == "cross":  # cross-attention 融合
            self.cross_norm_q = nn.LayerNorm(d_model)  # query 归一化
            self.cross_norm_kv = nn.LayerNorm(d_model)  # 图像 kv 归一化
            self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # 文本 query 看图像
            self.cross_out_norm = nn.LayerNorm(d_model)  # FFN 前归一化
            self.cross_mlp = nn.Sequential(  # 文本侧 FFN
                nn.Linear(d_model, d_model * 2),  # 升维
                nn.GELU(),  # 激活
                nn.Linear(d_model * 2, d_model),  # 降维
            )  # 结束 MLP
        else:  # token concatenation 融合
            self.concat_layer = nn.TransformerEncoderLayer(  # 图像和文本放在同一序列
                d_model=d_model,  # 宽度
                nhead=n_heads,  # 头数
                dim_feedforward=d_model * 2,  # FFN 宽度
                dropout=0.1,  # dropout
                activation="gelu",  # 激活
                batch_first=True,  # (B,S,D)
                norm_first=True,  # pre-norm
            )  # 结束 layer

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 前向
        B, L = input_ids.shape  # 文本形状
        image_tokens = self.patch_embed(images)  # (B,64,D)
        positions = torch.arange(L, device=input_ids.device)  # 文本位置
        text_tokens = self.text_embedding(input_ids) + self.text_pos(positions).unsqueeze(0)  # (B,L,D)
        if self.fusion == "cross":  # cross-attention
            q = self.cross_norm_q(text_tokens)  # query
            kv = self.cross_norm_kv(image_tokens)  # key/value
            out, _ = self.cross_attn(q, kv, kv, need_weights=False)  # 文本查询图像
            text_tokens = text_tokens + out  # 残差
            text_tokens = text_tokens + self.cross_mlp(self.cross_out_norm(text_tokens))  # FFN 残差
            mask = attention_mask.unsqueeze(-1)  # (B,L,1)
            pooled = (text_tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # 有效文本平均
        else:  # token concatenation
            sequence = torch.cat([image_tokens, text_tokens], dim=1)  # (B,64+L,D)
            padding = torch.cat(  # 图像有效，文本按 mask
                [torch.zeros((B, 64), dtype=torch.bool, device=images.device), ~attention_mask.bool()], dim=1  # mask
            )  # 结束 padding
            sequence = self.concat_layer(sequence, src_key_padding_mask=padding)  # 图像和文本一起自注意力
            text_part = sequence[:, 64:, :]  # 取文本部分
            mask = attention_mask.unsqueeze(-1)  # (B,L,1)
            pooled = (text_part * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # 有效文本平均
        return self.head(self.norm(pooled))  # (B,10)
