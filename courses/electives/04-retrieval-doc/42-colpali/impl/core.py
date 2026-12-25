"""A tiny ColPali style late-interaction retrieval model.

ColPali encodes each document page as a set of visual patch embeddings and
each query as token embeddings. Retrieval uses MaxSim: for every query token
take its maximum similarity to any document patch, then sum over query tokens.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 初始化 logit_scale
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层
import torch.nn.functional as F  # 归一化


class DocumentEncoder(nn.Module):  # 图像文档 → 64 个归一化 patch 向量
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = nn.Conv2d(3, d_model, kernel_size=4, stride=4)  # 32x32 -> 8x8
        self.pos_embedding = nn.Parameter(torch.zeros(1, 64, d_model))  # 64 个 patch 的位置
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)  # 初始化
        self.block = nn.TransformerEncoderLayer(  # 一层视觉上下文
            d_model=d_model,  # 宽度
            nhead=n_heads,  # 头数
            dim_feedforward=d_model * 2,  # FFN 宽度
            dropout=0.1,  # dropout
            activation="gelu",  # 激活
            batch_first=True,  # (B,S,D)
            norm_first=True,  # pre-norm
        )  # 结束 block
        self.norm = nn.LayerNorm(d_model)  # 输出归一化

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.patch_embed(images)  # (B,D,8,8)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B,64,D)
        tokens = tokens + self.pos_embedding  # 加位置
        tokens = self.block(tokens)  # 视觉上下文交互
        return F.normalize(self.norm(tokens), dim=-1)  # (B,64,D) 每个 patch 独立归一化


class QueryEncoder(nn.Module):  # 文本 query → 每 token 一个归一化向量
    def __init__(self, vocab_size: int, d_model: int = 64, max_len: int = 5) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.token_embedding = nn.Embedding(vocab_size, d_model)  # 词 token embedding
        self.pos_embedding = nn.Embedding(max_len, d_model)  # query 位置
        self.norm = nn.LayerNorm(d_model)  # 归一化

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:  # input_ids: (B,L)
        pos = torch.arange(input_ids.size(1), device=input_ids.device)  # 位置下标
        x = self.token_embedding(input_ids) + self.pos_embedding(pos).unsqueeze(0)  # (B,L,D)
        return F.normalize(self.norm(x), dim=-1)  # (B,L,D) 每个 token 归一化


class MiniColPali(nn.Module):  # 多向量 query/document 编码 + MaxSim
    def __init__(self, query_vocab_size: int, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.query_encoder = QueryEncoder(query_vocab_size, d_model)  # 文本多向量编码器
        self.doc_encoder = DocumentEncoder(d_model, n_heads)  # 文档 patch 多向量编码器
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))  # 学习温度

    def encode_queries(self, query_ids: torch.Tensor) -> torch.Tensor:  # 多向量 query
        return self.query_encoder(query_ids)  # (Bq,Lq,D)

    def encode_docs(self, images: torch.Tensor) -> torch.Tensor:  # 多向量文档
        return self.doc_encoder(images)  # (Bd,Nd,D)

    def maxsim(self, query_emb: torch.Tensor, doc_emb: torch.Tensor) -> torch.Tensor:  # MaxSim 相似度
        sim = torch.einsum("qld,knd->qkln", query_emb, doc_emb)  # (Bq,Bd,Lq,Nd)
        return sim.max(dim=-1).values.sum(dim=-1)  # 每个 query token 取最大 patch 后求和 → (Bq,Bd)

    def forward(self, query_ids: torch.Tensor, images: torch.Tensor):  # 返回相似度矩阵和表征
        query_emb = self.encode_queries(query_ids)  # query 多向量
        doc_emb = self.encode_docs(images)  # document 多向量
        scores = self.maxsim(query_emb, doc_emb) * self.logit_scale.exp()  # 带温度分数
        return scores, query_emb, doc_emb  # 三件输出
