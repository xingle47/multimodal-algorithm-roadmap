"""A tiny query-conditioned visual-language model for the capstone lab.

VILA connects a visual encoder, a projector, and an autoregressive LLM.  This
teaching file keeps the same interface idea (visual tokens + a text query) but
replaces the large backbone with a four-token scene encoder and a cross-modal
adapter.  It is a mechanism-level model, not a reproduction of VILA.
"""

from __future__ import annotations  # 允许类型注解延迟求值，简化前向类型标注
import math  # 用 sqrt 把注意力分数缩放到稳定量级
import torch  # 导入 PyTorch 主包
from torch import nn  # 导入 Linear、LayerNorm、Embedding 等常用层
from torch.nn import functional as F  # 导入 unfold 等函数式算子


class ObjectTokenEncoder(nn.Module):  # 把 2x2 个物体格子编码成 4 个视觉 token
    def __init__(self, cell_size: int, d_model: int, hidden: int) -> None:  # 初始化视觉 token 编码器
        super().__init__()  # 调用 nn.Module 构造函数，注册子模块与参数
        self.cell_size = cell_size  # 保存格子边长，前向时用 unfold 切图
        in_features = 3 * cell_size * cell_size  # 每个格子展平后的 RGB 像素维度
        self.token_mlp = nn.Sequential(  # 用共享 MLP 把每个格子变成 D 维 token
            nn.LayerNorm(in_features),  # 对每个格子的原始像素做归一化，稳定尺度
            nn.Linear(in_features, hidden),  # 192 维像素 -> hidden 维中间表示
            nn.GELU(),  # 非线性激活，帮助区分形状与颜色组合
            nn.Linear(hidden, d_model),  # hidden 维 -> D 维视觉 token
        )  # 结束 token_mlp
        self.position = nn.Parameter(torch.zeros(1, 4, d_model))  # 4 个格子的可学习位置编码
        self.norm = nn.LayerNorm(d_model)  # 输出归一化，和 T5/LLaVA 式投影层衔接

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B, 3, 16, 16)
        cells = F.unfold(images, kernel_size=self.cell_size, stride=self.cell_size)  # (B, 3*8*8, 4)
        cells = cells.transpose(1, 2)  # (B, 4, 192)，第二维变成物体格子
        tokens = self.token_mlp(cells)  # (B, 4, D)，每个格子一个视觉 token
        tokens = tokens + self.position  # 加入位置信息，形状仍为 (B, 4, D)
        return self.norm(tokens)  # 返回归一化后的视觉 token 序列


class TextQueryEncoder(nn.Module):  # 把短查询词编码成一个查询向量
    def __init__(self, vocab_size: int, d_model: int) -> None:  # 初始化文本查询编码器
        super().__init__()  # 调用父类构造函数
        self.embedding = nn.Embedding(vocab_size, d_model)  # 查询 token id -> D 维向量
        self.norm = nn.LayerNorm(d_model)  # 对平均后的查询向量做归一化
        self.proj = nn.Linear(d_model, d_model)  # 线性投影，方便与视觉 token 做点积

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # tokens: (B, 2) 的整数 id
        x = self.embedding(tokens)  # (B, 2, D)，每个查询 token 变成向量
        pooled = x.mean(dim=1)  # (B, D)，这里用平均池化代替真实 LLM
        pooled = self.norm(pooled)  # 稳定查询向量尺度
        return self.proj(pooled)  # 返回 (B, D) 的查询向量


class CrossModalAdapter(nn.Module):  # 文本查询对视觉 token 做交叉注意力
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:  # 初始化适配器
        super().__init__()  # 调用父类构造函数
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"  # 每个头的维度需要是整数
        self.n_heads = n_heads  # 保存头数，前向时拆分张量
        self.head_dim = d_model // n_heads  # 每个头的通道数
        self.norm_q = nn.LayerNorm(d_model)  # 查询进入注意力前的归一化
        self.norm_mem = nn.LayerNorm(d_model)  # 视觉记忆进入注意力前的归一化
        self.q_proj = nn.Linear(d_model, d_model)  # 文本查询 -> Q
        self.kv_proj = nn.Linear(d_model, 2 * d_model)  # 视觉 token -> K 和 V
        self.out_proj = nn.Linear(d_model, d_model)  # 多头结果拼回 D 维
        self.drop = nn.Dropout(dropout)  # 输出 dropout，本实验默认关闭
        self.ffn = nn.Sequential(  # 注意力之后的两层前馈网络
            nn.LayerNorm(d_model),  # FFN 前再做一次归一化
            nn.Linear(d_model, 2 * d_model),  # D -> 2D
            nn.GELU(),  # 非线性激活
            nn.Dropout(dropout),  # 隐藏层 dropout
            nn.Linear(2 * d_model, d_model),  # 2D -> D，回到残差维度
            nn.Dropout(dropout),  # 输出 dropout
        )  # 结束 FFN

    def forward(self, text_query: torch.Tensor, image_tokens: torch.Tensor) -> torch.Tensor:  # 融合查询与视觉 token
        batch_size, num_tokens, d_model = image_tokens.shape  # 解包 batch、视觉 token 数和维度
        q = self.q_proj(self.norm_q(text_query))  # (B, D) 的查询投影
        q = q.view(batch_size, self.n_heads, 1, self.head_dim)  # (B, H, 1, Dh)，文本只有 1 个位置
        kv = self.kv_proj(self.norm_mem(image_tokens))  # (B, N, 2D) 的键值投影
        k, v = kv.chunk(2, dim=-1)  # 各为 (B, N, D)
        k = k.view(batch_size, num_tokens, self.n_heads, self.head_dim)  # (B, N, H, Dh)
        k = k.transpose(1, 2)  # (B, H, N, Dh)
        v = v.view(batch_size, num_tokens, self.n_heads, self.head_dim)  # (B, N, H, Dh)
        v = v.transpose(1, 2)  # (B, H, N, Dh)
        scores = q @ k.transpose(-2, -1)  # (B, H, 1, N)，每个头对视觉 token 打分
        scores = scores / math.sqrt(self.head_dim)  # 缩放点积，防止 softmax 饱和
        weights = torch.softmax(scores, dim=-1)  # (B, H, 1, N)，沿视觉 token 维归一化
        context = weights @ v  # (B, H, 1, Dh)，按权重汇总视觉信息
        context = context.transpose(1, 2).reshape(batch_size, d_model)  # (B, D)
        fused = text_query + self.drop(self.out_proj(context))  # 残差连接回到查询表示
        fused = fused + self.ffn(fused)  # 第二个残差：FFN 更新融合表示
        return fused  # (B, D)，可直接送入分类头


class TinyVLM(nn.Module):  # 候选 VLM：视觉 token + 文本查询 + 交叉注意力适配器
    def __init__(  # 初始化微型 VLM
        self,  # 当前实例
        vocab_size: int,  # 查询词表大小
        num_classes: int,  # 形状类别数
        d_model: int = 64,  # 隐藏维度
        hidden: int = 128,  # 视觉 token MLP 的中间维度
        n_heads: int = 4,  # 交叉注意力头数
        cell_size: int = 8,  # 每个物体格子的边长
    ) -> None:  # 无返回值
        super().__init__()  # 调用父类构造函数
        self.vision = ObjectTokenEncoder(cell_size, d_model, hidden)  # 图像 -> 4 个视觉 token
        self.text = TextQueryEncoder(vocab_size, d_model)  # 查询 token -> 查询向量
        self.adapter = CrossModalAdapter(d_model, n_heads)  # 查询读取视觉 token
        self.classifier = nn.Sequential(  # 融合表示 -> 形状 logits
            nn.LayerNorm(d_model),  # 分类前归一化
            nn.Linear(d_model, d_model),  # 先做一层非线性变换
            nn.GELU(),  # 增加表达能力
            nn.Linear(d_model, num_classes),  # 输出每个形状的 logits
        )  # 结束分类头

    def forward(self, images: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:  # 图像与文本一起前向
        image_tokens = self.vision(images)  # (B, 4, D)
        query = self.text(text_tokens)  # (B, D)
        fused = self.adapter(query, image_tokens)  # (B, D)
        return self.classifier(fused)  # (B, num_classes)


class TextOnlyBaseline(nn.Module):  # 只使用文本查询的基线
    def __init__(self, vocab_size: int, num_classes: int, d_model: int = 64) -> None:  # 初始化文本基线
        super().__init__()  # 调用父类构造函数
        self.text = TextQueryEncoder(vocab_size, d_model)  # 与主模型同款的文本编码器
        self.head = nn.Sequential(  # 文本向量 -> 类别 logits
            nn.LayerNorm(d_model),  # 分类前归一化
            nn.Linear(d_model, d_model),  # 一层隐藏变换
            nn.GELU(),  # 非线性
            nn.Linear(d_model, num_classes),  # 输出类别数
        )  # 结束分类头

    def forward(self, images: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:  # 接收同样的输入签名
        _ = images  # 该基线刻意忽略图像，保留统一接口
        return self.head(self.text(text_tokens))  # 只用查询文本预测形状


class VisionOnlyBaseline(nn.Module):  # 只使用图像的基线
    def __init__(self, num_classes: int, d_model: int = 64, hidden: int = 128, cell_size: int = 8) -> None:  # 初始化视觉基线
        super().__init__()  # 调用父类构造函数
        self.vision = ObjectTokenEncoder(cell_size, d_model, hidden)  # 与主模型同款的视觉编码器
        self.head = nn.Sequential(  # 视觉向量 -> 类别 logits
            nn.LayerNorm(d_model),  # 分类前归一化
            nn.Linear(d_model, d_model),  # 一层隐藏变换
            nn.GELU(),  # 非线性
            nn.Linear(d_model, num_classes),  # 输出类别数
        )  # 结束分类头

    def forward(self, images: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:  # 接收同样的输入签名
        _ = text_tokens  # 该基线刻意忽略文本，保留统一接口
        tokens = self.vision(images)  # (B, 4, D)
        pooled = tokens.mean(dim=1)  # (B, D)，对四个物体 token 取平均
        return self.head(pooled)  # 不读取查询，只能给出与查询无关的预测
