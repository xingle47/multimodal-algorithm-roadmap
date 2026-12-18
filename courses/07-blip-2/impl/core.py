"""A tiny BLIP-2 style Q-Former.

The Q-Former is a small Transformer that maps image tokens into a fixed
number of learned query tokens. In real BLIP-2 the image encoder and the
language model are frozen and only the Q-Former is trained.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class ImageEncoder(nn.Module):  # 输出空间 token 的小 CNN
    def __init__(self, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 两层 stride-2 卷积得到 8x8 特征
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 32x32 -> 16x16
            nn.BatchNorm2d(32),  # 批归一化
            nn.ReLU(inplace=True),  # 非线性
            nn.Conv2d(32, d_model, kernel_size=3, stride=2, padding=1),  # 16x16 -> 8x8
            nn.BatchNorm2d(d_model),  # 批归一化
            nn.ReLU(inplace=True),  # 非线性
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=1, padding=1),  # 保持 8x8
            nn.ReLU(inplace=True),  # 非线性
        )  # 结束卷积网络
        self.d_model = d_model  # 保存通道数

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.net(images)  # (B,d_model,8,8)
        features = features.flatten(2)  # (B,d_model,64)
        return features.transpose(1, 2)  # (B,64,d_model)：64 个图像 token


class QFormerBlock(nn.Module):  # query 自注意力 + query 到图像交叉注意力
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(d_model)  # 自注意力前归一化
        self.self_attn = nn.MultiheadAttention(  # query 之间互相交流
            embed_dim=d_model,  # 向量维度
            num_heads=n_heads,  # 头数
            batch_first=True,  # 输入 (B,Q,D)
        )  # 结束 self_attn
        self.norm2 = nn.LayerNorm(d_model)  # 交叉注意力前归一化
        self.cross_attn = nn.MultiheadAttention(  # query 从图像 token 中取信息
            embed_dim=d_model,  # 向量维度
            num_heads=n_heads,  # 头数
            batch_first=True,  # 输入 (B,Q,D)
        )  # 结束 cross_attn
        self.norm3 = nn.LayerNorm(d_model)  # FFN 前归一化
        self.mlp = nn.Sequential(  # 逐 query 的前馈网络
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 非线性
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, queries: torch.Tensor, image_tokens: torch.Tensor) -> torch.Tensor:  # queries: (B,Q,D)，image_tokens: (B,N,D)
        q = self.norm1(queries)  # 归一化 query
        self_out, _ = self.self_attn(q, q, q, need_weights=False)  # query 内部自注意力
        x = queries + self_out  # 残差
        q = self.norm2(x)  # 交叉注意力前的 query
        cross_out, _ = self.cross_attn(q, image_tokens, image_tokens, need_weights=False)  # query 看图像
        x = x + cross_out  # 残差
        x = x + self.mlp(self.norm3(x))  # FFN 残差
        return x  # (B,Q,D)


class QFormer(nn.Module):  # 可学习的 query token + 多层 QFormerBlock
    def __init__(self, d_model: int = 64, n_heads: int = 4, num_queries: int = 4, num_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, d_model))  # 可学习的查询向量，形状 (1,Q,D)
        nn.init.trunc_normal_(self.query_tokens, std=0.02)  # 小方差初始化
        self.blocks = nn.ModuleList(  # 堆叠若干 QFormerBlock
            [QFormerBlock(d_model, n_heads) for _ in range(num_layers)]  # 列表推导式创建层
        )  # 结束 ModuleList
        self.norm = nn.LayerNorm(d_model)  # 最终归一化

    def forward(self, image_tokens: torch.Tensor) -> torch.Tensor:  # image_tokens: (B,N,D)
        B = image_tokens.size(0)  # batch 大小
        queries = self.query_tokens.expand(B, -1, -1)  # 复制到每个样本： (B,Q,D)
        for block in self.blocks:  # 逐层交互
            queries = block(queries, image_tokens)  # 每层 query 都与图像交互
        return self.norm(queries)  # 输出固定 Q 个视觉摘要


class MiniBLIP2(nn.Module):  # 图像 token + Q-Former + 分类头的最小模型
    def __init__(self, num_classes: int = 10, d_model: int = 64, n_heads: int = 4, num_queries: int = 4, num_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = ImageEncoder(d_model)  # 图像 token 编码器
        self.qformer = QFormer(d_model, n_heads, num_queries, num_layers)  # Q-Former
        self.head = nn.Linear(d_model, num_classes)  # 用 query 的平均表示分类

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        image_tokens = self.image_encoder(images)  # (B,64,D)
        queries = self.qformer(image_tokens)  # (B,Q,D)
        pooled = queries.mean(dim=1)  # 对 Q 个 query 取平均，得到 (B,D)
        return self.head(pooled)  # (B,num_classes)
