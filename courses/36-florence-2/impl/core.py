"""A tiny Florence-2 style task-token seq2seq model.

Florence-2 uses task prompt tokens and one seq2seq decoder for many vision
tasks. This lab uses two task tokens: <CLS> predicts one class token and
<DESC> predicts a two-token structured description [animal/vehicle, class].
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class PatchEncoder(nn.Module):  # 4x4 patch 视觉编码器
    def __init__(self, d_model: int = 64, patch_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 32x32 -> 8x8
        self.norm = nn.LayerNorm(d_model)  # token 归一化

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,D,8,8)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B,64,D)
        return self.norm(tokens)  # 返回归一化视觉 token


class MiniFlorence2(nn.Module):  # 任务 token + decoder-only seq2seq 头
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, max_len: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = PatchEncoder(d_model)  # 视觉编码器
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 任务/输出 token embedding
        self.pos_embedding = nn.Embedding(max_len, d_model)  # decoder 位置 embedding
        decoder_layer = nn.TransformerDecoderLayer(  # 单层 decoder 模板
            d_model=d_model,  # 宽度
            nhead=n_heads,  # 头数
            dim_feedforward=d_model * 2,  # FFN 宽度
            dropout=0.1,  # dropout
            activation="gelu",  # 激活
            batch_first=True,  # (B,S,D)
            norm_first=True,  # pre-norm
        )  # 结束层
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)  # 两层 decoder
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, vocab_size)  # 统一词表输出

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:  # 图像 memory
        return self.image_encoder(images)  # (B,64,D)

    def decode(self, tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:  # 给定 decoder 输入 token
        L = tokens.size(1)  # 当前长度
        positions = torch.arange(L, device=tokens.device)  # 位置下标
        x = self.token_embedding(tokens) + self.pos_embedding(positions).unsqueeze(0)  # (B,L,D)
        causal = torch.triu(  # 因果掩码
            torch.full((L, L), float("-inf"), device=tokens.device), diagonal=1  # 上三角为 -inf
        )  # 结束 mask
        out = self.decoder(x, memory, tgt_mask=causal)  # 自回归 decoder 看图像 memory
        return self.head(self.norm(out))  # (B,L,vocab_size)

    def forward(self, images: torch.Tensor, decoder_input_ids: torch.Tensor) -> torch.Tensor:  # 训练/teacher forcing
        memory = self.encode_image(images)  # (B,64,D)
        return self.decode(decoder_input_ids, memory)  # (B,L,V)

    @torch.no_grad()  # 生成不记录梯度
    def generate(self, images: torch.Tensor, task_token: int, max_new_tokens: int) -> torch.Tensor:  # 贪心生成
        memory = self.encode_image(images)  # 图像 memory
        B = images.size(0)  # batch 大小
        tokens = torch.full((B, 1), task_token, dtype=torch.long, device=images.device)  # 只给任务 token
        for _ in range(max_new_tokens):  # 固定生成步数
            logits = self.decode(tokens, memory)  # 当前前缀输出
            next_token = logits[:, -1].argmax(dim=-1, keepdim=True)  # 贪心下一个 token
            tokens = torch.cat([tokens, next_token], dim=1)  # 拼到前缀
        return tokens  # (B,1+max_new_tokens)
