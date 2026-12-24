"""A tiny PaliGemma style prefix-LM visual classifier.

PaliGemma uses a prefix-LM objective: image/prompt tokens are the prefix and
can attend bidirectionally, while answer tokens are generated causally. This
lab uses the same mask shape with one [ANSWER] token for classification.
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


class MiniPaliGemma(nn.Module):  # Prefix-LM 视觉分类器
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, max_text_len: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 64 个图像 token
        self.text_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 字符 prompt embedding
        self.answer_token = nn.Parameter(torch.zeros(1, 1, d_model))  # 可学习 [ANSWER] token
        nn.init.trunc_normal_(self.answer_token, std=0.02)  # 初始化
        self.pos_embed = nn.Parameter(  # 整个序列的绝对位置
            torch.zeros(1, 64 + max_text_len + 1, d_model)  # 图像 + prompt + answer
        )  # 结束位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)  # 初始化
        self.blocks = nn.ModuleList(  # Transformer encoder 层
            [  # 列表开始
                nn.TransformerEncoderLayer(  # 每个 block
                    d_model=d_model,  # 宽度
                    nhead=n_heads,  # 头数
                    dim_feedforward=d_model * 2,  # FFN 宽度
                    dropout=0.1,  # dropout
                    activation="gelu",  # 激活
                    batch_first=True,  # (B,S,D)
                    norm_first=True,  # pre-norm
                )  # 结束 layer
                for _ in range(n_layers)  # n_layers 层
            ]  # 列表结束
        )  # 结束 ModuleList
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, 10)  # 10 类分类头

    def prefix_mask(self, prefix_len: int, total_len: int, device: torch.device) -> torch.Tensor:  # 构造 prefix-LM attention mask
        mask = torch.ones((total_len, total_len), dtype=torch.bool, device=device)  # 默认全部屏蔽，True 表示不可注意
        mask[:prefix_len, :prefix_len] = False  # 图像+prompt 的 prefix 可以互相注意
        for i in range(prefix_len, total_len):  # 回答 token 只能看到自己和之前的 token
            mask[i, : i + 1] = False  # 当前因果可见范围
        return mask  # (S,S) bool

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 前向
        B = images.size(0)  # batch 大小
        image_tokens = self.patch_embed(images)  # (B,64,D)
        text_tokens = self.text_embedding(input_ids)  # (B,L,D)
        answer = self.answer_token.expand(B, -1, -1)  # (B,1,D)
        sequence = torch.cat([image_tokens, text_tokens, answer], dim=1)  # (B,64+L+1,D)
        sequence = sequence + self.pos_embed[:, : sequence.size(1)]  # 加位置编码
        prefix_len = 64 + input_ids.size(1)  # image + prompt 作为 prefix
        total_len = prefix_len + 1  # 再加一个 answer token
        mask = self.prefix_mask(prefix_len, total_len, images.device)  # (S,S)
        text_padding = ~attention_mask.bool()  # 文本 padding 为 True
        padding_mask = torch.cat(  # 图像/答案不 padding
            [torch.zeros((B, 64), dtype=torch.bool, device=images.device), text_padding, torch.zeros((B, 1), dtype=torch.bool, device=images.device)],  # 三段 mask
            dim=1,  # 沿序列维拼接
        )  # 结束 padding mask
        for block in self.blocks:  # 逐层
            sequence = block(sequence, src_mask=mask, src_key_padding_mask=padding_mask)  # prefix-LM attention
        answer_output = sequence[:, -1]  # 取最后一个 [ANSWER] 的输出
        return self.head(self.norm(answer_output))  # (B,10)


# PaliGemma 还会把检测框/分割编码成 location/segmentation tokens；
# 本课的简化实验集中在 prefix-LM 的注意力掩码。
