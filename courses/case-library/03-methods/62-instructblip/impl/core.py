"""A tiny InstructBLIP style instruction-aware Q-Former.

InstructBLIP lets instruction text participate in Q-Former query generation,
not just in the LLM. This lab makes each query cross-attend to image tokens
and instruction tokens, then uses two heads (10-class / animal-vehicle).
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


class InstructionAwareBlock(nn.Module):  # query 自注意力 + 图像交叉 + 指令交叉 + FFN
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(d_model)  # query 自注意力前归一化
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # query 内部交流
        self.norm2 = nn.LayerNorm(d_model)  # 图像交叉前归一化
        self.image_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # query 看图像
        self.norm3 = nn.LayerNorm(d_model)  # 指令交叉前归一化
        self.inst_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # query 看指令
        self.norm4 = nn.LayerNorm(d_model)  # FFN 前归一化
        self.mlp = nn.Sequential(  # 前馈
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, queries: torch.Tensor, image_tokens: torch.Tensor, instruction_tokens: torch.Tensor, instruction_mask: torch.Tensor) -> torch.Tensor:  # 前向
        q = self.norm1(queries)  # 归一化
        queries = queries + self.self_attn(q, q, q, need_weights=False)[0]  # query 自注意力残差
        q = self.norm2(queries)  # 归一化
        queries = queries + self.image_attn(q, image_tokens, image_tokens, need_weights=False)[0]  # 读图像
        q = self.norm3(queries)  # 归一化
        queries = queries + self.inst_attn(  # 读指令
            q, instruction_tokens, instruction_tokens,  # Q 是 query，K/V 是指令 token
            key_padding_mask=~instruction_mask.bool(),  # 屏蔽指令 padding
            need_weights=False,  # 不返回权重
        )[0]  # 结束指令交叉
        queries = queries + self.mlp(self.norm4(queries))  # FFN 残差
        return queries  # (B,Q,D)


class InstructionAwareQFormer(nn.Module):  # 可学习 query + 指令感知 block
    def __init__(self, d_model: int = 64, n_heads: int = 4, num_queries: int = 8, num_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, d_model))  # 可学习 query
        nn.init.trunc_normal_(self.query_tokens, std=0.02)  # 初始化
        self.blocks = nn.ModuleList([InstructionAwareBlock(d_model, n_heads) for _ in range(num_layers)])  # n_layers 层
        self.norm = nn.LayerNorm(d_model)  # 输出归一化

    def forward(self, image_tokens: torch.Tensor, instruction_tokens: torch.Tensor, instruction_mask: torch.Tensor) -> torch.Tensor:  # 返回 query 表示
        B = image_tokens.size(0)  # batch 大小
        queries = self.query_tokens.expand(B, -1, -1)  # (B,Q,D)
        for block in self.blocks:  # 逐层
            queries = block(queries, image_tokens, instruction_tokens, instruction_mask)  # 读图像和指令
        return self.norm(queries)  # (B,Q,D)


class MiniInstructBLIP(nn.Module):  # instruction-aware Q-Former + 双任务头
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, num_queries: int = 8, num_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 图像 token
        self.instruction_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 指令字符 embedding
        self.qformer = InstructionAwareQFormer(d_model, n_heads, num_queries, num_layers)  # instruction-aware Q-Former
        self.class_head = nn.Linear(d_model, 10)  # 精确 10 类任务
        self.binary_head = nn.Linear(d_model, 2)  # animal/vehicle 二分类任务

    def encode_queries(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 返回 Q 个 query
        image_tokens = self.patch_embed(images)  # (B,64,D)
        instruction_tokens = self.instruction_embedding(input_ids)  # (B,L,D)
        return self.qformer(image_tokens, instruction_tokens, attention_mask)  # (B,Q,D)

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):  # 返回两个任务的 logits
        queries = self.encode_queries(images, input_ids, attention_mask)  # (B,Q,D)
        pooled = queries.mean(dim=1)  # 平均 Q 个 query
        return self.class_head(pooled), self.binary_head(pooled)  # (B,10), (B,2)
