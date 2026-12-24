# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""多模态融合最小机制：early concat、late fusion 与 Perceiver 式 latent bottleneck。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import math  # 注意力缩放
import torch  # 导入 PyTorch
from torch import nn  # 神经网络模块


class MultiheadAttention(nn.Module):  # 手写多头注意力
    def __init__(self, d_model: int, n_heads: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert d_model % n_heads == 0  # 维度必须整除
        self.d_model = d_model  # 模型维度
        self.n_heads = n_heads  # 头数
        self.head_dim = d_model // n_heads  # 每头维度
        self.q_proj = nn.Linear(d_model, d_model)  # Q 投影
        self.k_proj = nn.Linear(d_model, d_model)  # K 投影
        self.v_proj = nn.Linear(d_model, d_model)  # V 投影
        self.out_proj = nn.Linear(d_model, d_model)  # 输出投影

    def forward(  # 前向
        self,  # 实例
        query: torch.Tensor,  # (B,Tq,d_model)
        key: torch.Tensor,  # (B,Tk,d_model)
        value: torch.Tensor,  # (B,Tk,d_model)
    ) -> torch.Tensor:  # 返回 (B,Tq,d_model)
        b, tq, _ = query.shape  # 批大小与 query 长度
        tk = key.size(1)  # key/value 长度
        q = self.q_proj(query).view(b, tq, self.n_heads, self.head_dim).transpose(1, 2)  # (B,H,Tq,D)
        k = self.k_proj(key).view(b, tk, self.n_heads, self.head_dim).transpose(1, 2)  # (B,H,Tk,D)
        v = self.v_proj(value).view(b, tk, self.n_heads, self.head_dim).transpose(1, 2)  # (B,H,Tk,D)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # (B,H,Tq,Tk)
        probs = scores.softmax(dim=-1)  # 注意力权重
        out = probs @ v  # (B,H,Tq,D)
        out = out.transpose(1, 2).contiguous().view(b, tq, self.d_model)  # 合并多头
        return self.out_proj(out)  # (B,Tq,d_model)


class ModalityEmbedder(nn.Module):  # 把图像/文本 token 投影到同一空间并加位置与模态编码
    def __init__(  # 构造函数
        self,  # 实例
        token_dim: int,  # 原始 token 维度
        d_model: int,  # 统一维度
        n_img: int,  # 图像 token 数
        n_txt: int,  # 文本 token 数
    ) -> None:  # 无返回
        super().__init__()  # 初始化父类
        self.img_proj = nn.Linear(token_dim, d_model)  # 图像 token 投影
        self.txt_proj = nn.Linear(token_dim, d_model)  # 文本 token 投影
        self.img_pos = nn.Embedding(n_img, d_model)  # 图像位置编码
        self.txt_pos = nn.Embedding(n_txt, d_model)  # 文本位置编码
        self.img_mod = nn.Parameter(torch.zeros(1, 1, d_model))  # 图像模态编码
        self.txt_mod = nn.Parameter(torch.zeros(1, 1, d_model))  # 文本模态编码

    def forward(  # 前向
        self,  # 实例
        image_tokens: torch.Tensor,  # (B,n_img,token_dim)
        text_tokens: torch.Tensor,  # (B,n_txt,token_dim)
    ) -> tuple[torch.Tensor, torch.Tensor]:  # 返回统一后的两种模态
        image = self.img_proj(image_tokens) + self.img_mod  # (B,n_img,d_model)
        text = self.txt_proj(text_tokens) + self.txt_mod  # (B,n_txt,d_model)
        img_index = torch.arange(image.size(1), device=image.device)  # 图像位置下标
        txt_index = torch.arange(text.size(1), device=text.device)  # 文本位置下标
        image = image + self.img_pos(img_index).unsqueeze(0)  # 加图像位置编码
        text = text + self.txt_pos(txt_index).unsqueeze(0)  # 加文本位置编码
        return image, text  # 返回两种模态 token


class TokenSelfAttentionBlock(nn.Module):  # early fusion 用的 Transformer block
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.attn = MultiheadAttention(d_model, n_heads)  # 自注意力
        self.norm1 = nn.LayerNorm(d_model)  # attention 前归一化
        self.norm2 = nn.LayerNorm(d_model)  # FFN 前归一化
        self.mlp = nn.Sequential(  # 前馈
            nn.Linear(d_model, d_ff),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_ff, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        h = self.norm1(x)  # 归一化后做注意力
        x = x + self.attn(h, h, h)  # 自注意力残差
        x = x + self.mlp(self.norm2(x))  # FFN 残差
        return x  # (B,T,d_model)


class EarlyFusion(nn.Module):  # 早融合：token 拼接后过 Transformer 再池化
    def __init__(  # 构造函数
        self,  # 实例
        token_dim: int,  # token 维度
        n_classes: int,  # 类别数
        d_model: int = 32,  # 隐藏维度
        n_heads: int = 4,  # 头数
        n_img: int = 8,  # 图像 token 数
        n_txt: int = 8,  # 文本 token 数
        n_layers: int = 2,  # 层数
        d_ff: int = 64,  # 前馈维度
    ) -> None:  # 无返回
        super().__init__()  # 初始化父类
        self.embed = ModalityEmbedder(token_dim, d_model, n_img, n_txt)  # 模态嵌入
        self.blocks = nn.ModuleList([TokenSelfAttentionBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])  # 堆叠层
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, n_classes)  # 分类头

    def forward(  # 前向
        self,  # 实例
        image_tokens: torch.Tensor,  # (B,n_img,token_dim)
        text_tokens: torch.Tensor,  # (B,n_txt,token_dim)
    ) -> torch.Tensor:  # 返回 (B,n_classes)
        image, text = self.embed(image_tokens, text_tokens)  # 各自投影
        x = torch.cat([image, text], dim=1)  # (B,n_img+n_txt,d_model)
        for block in self.blocks:  # 逐层 self-attention
            x = block(x)  # 更新全部 token
        pooled = self.norm(x).mean(dim=1)  # 平均池化 (B,d_model)
        return self.head(pooled)  # (B,n_classes)


class LateFusion(nn.Module):  # 晚融合：各模态先池化编码，再拼接分类
    def __init__(  # 构造函数
        self,  # 实例
        token_dim: int,  # token 维度
        n_classes: int,  # 类别数
        hidden: int = 32,  # 隐藏维度
    ) -> None:  # 无返回
        super().__init__()  # 初始化父类
        self.image_encoder = nn.Sequential(  # 图像分支
            nn.Linear(token_dim, hidden),  # 输入投影
            nn.ReLU(),  # 激活
            nn.Linear(hidden, hidden),  # 隐藏层
            nn.ReLU(),  # 激活
        )  # 结束图像分支
        self.text_encoder = nn.Sequential(  # 文本分支
            nn.Linear(token_dim, hidden),  # 输入投影
            nn.ReLU(),  # 激活
            nn.Linear(hidden, hidden),  # 隐藏层
            nn.ReLU(),  # 激活
        )  # 结束文本分支
        self.head = nn.Sequential(  # 融合后分类
            nn.Linear(2 * hidden, hidden),  # 拼接后投影
            nn.ReLU(),  # 激活
            nn.Linear(hidden, n_classes),  # 分类输出
        )  # 结束分类头

    def forward(  # 前向
        self,  # 实例
        image_tokens: torch.Tensor,  # (B,n_img,token_dim)
        text_tokens: torch.Tensor,  # (B,n_txt,token_dim)
    ) -> torch.Tensor:  # 返回 (B,n_classes)
        image_summary = self.image_encoder(image_tokens.mean(dim=1))  # 池化后编码 (B,hidden)
        text_summary = self.text_encoder(text_tokens.mean(dim=1))  # 池化后编码 (B,hidden)
        return self.head(torch.cat([image_summary, text_summary], dim=1))  # 拼接并分类


class PerceiverBlock(nn.Module):  # Perceiver 最小块：cross-attn + self-attn + FFN
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.cross_attn = MultiheadAttention(d_model, n_heads)  # latent 查询输入 token
        self.cross_norm = nn.LayerNorm(d_model)  # cross 前归一化
        self.self_attn = MultiheadAttention(d_model, n_heads)  # latent 内部交互
        self.self_norm = nn.LayerNorm(d_model)  # self 前归一化
        self.mlp_norm = nn.LayerNorm(d_model)  # FFN 前归一化
        self.mlp = nn.Sequential(  # 前馈
            nn.Linear(d_model, d_ff),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_ff, d_model),  # 降维
        )  # 结束 MLP

    def forward(  # 前向
        self,  # 实例
        latents: torch.Tensor,  # (B,L,d_model)
        tokens: torch.Tensor,  # (B,N,d_model)
    ) -> torch.Tensor:  # 返回 (B,L,d_model)
        latents = latents + self.cross_attn(self.cross_norm(latents), tokens, tokens)  # latent 读取输入
        h = self.self_norm(latents)  # 归一化 latent
        latents = latents + self.self_attn(h, h, h)  # latent 之间交互
        latents = latents + self.mlp(self.mlp_norm(latents))  # FFN 残差
        return latents  # 返回更新后的 latent


class LatentBottleneckFusion(nn.Module):  # Perceiver 风格：固定数量 latent 压缩多模态序列
    def __init__(  # 构造函数
        self,  # 实例
        token_dim: int,  # token 维度
        n_classes: int,  # 类别数
        d_model: int = 32,  # 隐藏维度
        n_heads: int = 4,  # 头数
        n_latents: int = 8,  # latent 数量
        n_img: int = 8,  # 图像 token 数
        n_txt: int = 8,  # 文本 token 数
        n_layers: int = 2,  # Perceiver block 数
        d_ff: int = 64,  # 前馈维度
    ) -> None:  # 无返回
        super().__init__()  # 初始化父类
        self.embed = ModalityEmbedder(token_dim, d_model, n_img, n_txt)  # 模态嵌入
        self.latents = nn.Parameter(torch.randn(n_latents, d_model) * 0.02)  # 可学习 latent queries
        self.latent_pos = nn.Parameter(torch.zeros(n_latents, d_model))  # latent 位置编码
        self.blocks = nn.ModuleList([PerceiverBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])  # 堆叠块
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model * n_latents, n_classes)  # 分类头读取每个 latent

    def forward(  # 前向
        self,  # 实例
        image_tokens: torch.Tensor,  # (B,n_img,token_dim)
        text_tokens: torch.Tensor,  # (B,n_txt,token_dim)
    ) -> torch.Tensor:  # 返回 (B,n_classes)
        image, text = self.embed(image_tokens, text_tokens)  # 各自投影
        tokens = torch.cat([image, text], dim=1)  # (B,n_img+n_txt,d_model)
        latents = (self.latents + self.latent_pos).unsqueeze(0).expand(tokens.size(0), -1, -1)  # (B,L,d_model)
        for block in self.blocks:  # 逐块压缩与交互
            latents = block(latents, tokens)  # 更新 latent
        pooled = self.norm(latents).reshape(latents.size(0), -1)  # 展平 latent (B,L*d_model)
        return self.head(pooled)  # (B,n_classes)
