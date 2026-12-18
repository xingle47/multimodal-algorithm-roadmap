"""A tiny BLIP-style image-text matching branch.

BLIP trains three objectives: ITC (contrastive), ITM (matching) and LM
(captioning). This lab implements the matching branch, which is the piece
that needs cross-attention from text tokens to image tokens.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class ImageEncoder(nn.Module):  # 把 CIFAR 小图编码成一组 patch 风格 token
    def __init__(self, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化 nn.Module
        self.net = nn.Sequential(  # 三层卷积，输出空间特征
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 32x32 -> 16x16
            nn.BatchNorm2d(32),  # 批归一化
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(32, d_model, kernel_size=3, stride=2, padding=1),  # 16x16 -> 8x8
            nn.BatchNorm2d(d_model),  # 批归一化
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=1, padding=1),  # 8x8 -> 8x8
            nn.ReLU(inplace=True),  # 激活
        )  # 结束卷积部分
        self.d_model = d_model  # 保存通道数

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.net(images)  # (B,d_model,8,8)
        features = features.flatten(2)  # (B,d_model,64)
        return features.transpose(1, 2)  # (B,64,d_model)，64 个图像 token


class TextEncoder(nn.Module):  # 字符级文本编码器，加一个 [CLS] token
    def __init__(self, vocab_size: int, d_model: int = 64, max_len: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)  # 0 号保留给 padding
        self.position = nn.Embedding(max_len, d_model)  # 可学习位置编码，最多 max_len 个位置
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))  # 可学习的 [CLS]
        nn.init.trunc_normal_(self.cls_token, std=0.02)  # 小方差初始化
        self.max_len = max_len  # 保存长度上限

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):  # (B,L) 的字符 id 与 0/1 mask
        B, L = input_ids.shape  # 取 batch 和输入长度
        assert L + 1 <= self.max_len, "文本长度超过 TextEncoder 上限"  # 预留 [CLS] 位置
        token_emb = self.embedding(input_ids)  # (B,L,d_model)
        positions = torch.arange(L + 1, device=input_ids.device)  # 0..L 的位置
        pos_emb = self.position(positions).unsqueeze(0)  # (1,L+1,d_model)，加到 batch 上
        cls = self.cls_token.expand(B, -1, -1)  # (B,1,d_model)；expand 不复制数据
        x = torch.cat([cls, token_emb], dim=1) + pos_emb  # (B,L+1,d_model)
        cls_mask = torch.ones((B, 1), device=attention_mask.device, dtype=attention_mask.dtype)  # [CLS] 永远有效
        mask_all = torch.cat([cls_mask, attention_mask], dim=1)  # (B,L+1)
        return x, mask_all  # 返回文本 token 和新的 mask


class CrossModalBlock(nn.Module):  # 文本自注意力 + 文本到图像的交叉注意力
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(d_model)  # 自注意力前 LayerNorm
        self.self_attn = nn.MultiheadAttention(  # 文本内部的双向自注意力
            embed_dim=d_model,  # 向量维度
            num_heads=n_heads,  # 头数
            batch_first=True,  # 输入 (B,L,D)
        )  # 结束 self_attn
        self.norm2 = nn.LayerNorm(d_model)  # 交叉注意力前 LayerNorm
        self.cross_attn = nn.MultiheadAttention(  # 文本 query 看图像 key/value
            embed_dim=d_model,  # 向量维度
            num_heads=n_heads,  # 头数
            batch_first=True,  # 输入 (B,L,D)
        )  # 结束 cross_attn
        self.norm3 = nn.LayerNorm(d_model)  # MLP 前 LayerNorm
        self.mlp = nn.Sequential(  # 逐 token FFN
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 非线性
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, text_tokens: torch.Tensor, image_tokens: torch.Tensor, text_mask: torch.Tensor) -> torch.Tensor:  # 融合两种模态
        query = self.norm1(text_tokens)  # 归一化后的文本
        self_out, _ = self.self_attn(  # 文本内部自注意力
            query,  # Q
            query,  # K
            query,  # V
            key_padding_mask=~text_mask.bool(),  # padding 位置不参与注意力
            need_weights=False,  # 不返回注意力矩阵
        )  # 结束 self_attn
        x = text_tokens + self_out  # 自注意力残差
        query = self.norm2(x)  # 交叉注意力前的 query
        cross_out, _ = self.cross_attn(  # 文本 token 查询图像 token
            query,  # 文本 Q
            image_tokens,  # 图像 K
            image_tokens,  # 图像 V
            need_weights=False,  # 不返回权重
        )  # 结束 cross_attn
        x = x + cross_out  # 交叉注意力残差
        x = x + self.mlp(self.norm3(x))  # FFN 残差
        return x  # (B,L,D)


class MiniBLIP(nn.Module):  # 仅实现 BLIP 的 ITM（匹配）分支
    def __init__(self, vocab_size: int, d_model: int = 64, n_heads: int = 4, max_len: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = ImageEncoder(d_model)  # 图像 token 编码器
        self.text_encoder = TextEncoder(vocab_size, d_model, max_len)  # 文本 token 编码器
        self.fusion = CrossModalBlock(d_model, n_heads)  # 文本↔图像交叉注意力融合
        self.itm_head = nn.Linear(d_model, 1)  # 输出匹配 logit

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:  # 计算图文匹配 logits
        image_tokens = self.image_encoder(images)  # (B,N,D)
        text_tokens, mask_all = self.text_encoder(input_ids, attention_mask)  # (B,L+1,D)
        fused = self.fusion(text_tokens, image_tokens, mask_all)  # (B,L+1,D)
        cls = fused[:, 0]  # 取 [CLS] 作为序列级表示
        return self.itm_head(cls).squeeze(-1)  # (B,) 的匹配分数
