"""A small early-fusion VLM used as the survey lesson's synthesis model.

The survey has no single official network. This lab therefore implements a
pedagogical early-fusion model: image patch tokens and text tokens are put in
one sequence with modality-type embeddings and processed by a Transformer
encoder. It is not a reproduction of any one paper.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class PatchEmbed(nn.Module):  # 图像 patch 投影，输出视觉 token
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 无重叠 patch 线性投影
        self.patch_size = patch_size  # 保存 patch 大小

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,d_model,8,8)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B,64,d_model)
        return tokens  # 返回视觉 token


class EarlyFusionVLM(nn.Module):  # 图文拼接后一起送入 Transformer 的早期融合模型
    def __init__(  # 构造函数
        self,  # 当前实例
        vocab_size: int,  # 字符词表大小
        d_model: int = 64,  # 隐藏维度
        n_heads: int = 4,  # 头数
        num_patches: int = 64,  # 视觉 token 数（8x8）
        max_text_len: int = 32,  # 文本最大长度
        num_classes: int = 10,  # 分类类别数
    ) -> None:  # 无返回值
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model, patch_size=4)  # 图像 -> 64 个 token
        self.text_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 文本 token embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))  # 可学习的 [CLS]
        self.pos_embed = nn.Parameter(  # 序列级位置编码
            torch.zeros(1, 1 + num_patches + max_text_len, d_model)  # 1 个 cls + 64 图像 token + 文本
        )  # 结束位置编码
        self.image_type = nn.Parameter(torch.zeros(1, 1, d_model))  # 图像模态类型向量
        self.text_type = nn.Parameter(torch.zeros(1, 1, d_model))  # 文本模态类型向量
        nn.init.trunc_normal_(self.cls_token, std=0.02)  # 初始化 cls
        nn.init.trunc_normal_(self.pos_embed, std=0.02)  # 初始化位置
        self.encoder = nn.TransformerEncoderLayer(  # 一个标准的 Transformer encoder block
            d_model=d_model,  # 宽度
            nhead=n_heads,  # 头数
            dim_feedforward=d_model * 2,  # FFN 中间维度
            dropout=0.1,  # dropout
            activation="gelu",  # 激活函数
            batch_first=True,  # 输入 (B,S,D)
            norm_first=True,  # pre-norm
        )  # 结束 encoder layer
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 前向分类
        B = images.size(0)  # batch 大小
        image_tokens = self.patch_embed(images) + self.image_type  # (B,64,d_model)
        text_tokens = self.text_embed(input_ids) + self.text_type  # (B,L,d_model)
        cls = self.cls_token.expand(B, -1, -1)  # (B,1,d_model)
        sequence = torch.cat([cls, image_tokens, text_tokens], dim=1)  # (B,1+64+L,d_model)
        sequence = sequence + self.pos_embed[:, : sequence.size(1), :]  # 加位置编码
        cls_pad = torch.zeros((B, 1 + 64), device=attention_mask.device, dtype=torch.bool)  # cls/图像都不 padding
        text_pad = ~attention_mask.bool()  # 文本 padding 位置为 True
        padding_mask = torch.cat([cls_pad, text_pad], dim=1)  # (B,1+64+L)
        sequence = self.encoder(sequence, src_key_padding_mask=padding_mask)  # padding 位置不参与注意力
        sequence = self.norm(sequence)  # 归一化
        return self.head(sequence[:, 0])  # 用 [CLS] 分类
