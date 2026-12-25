"""A tiny Qwen2.5-VL style windowed vision Transformer.

Qwen2.5-VL uses window attention to reduce the quadratic cost of attention
on high-resolution images. This pedagogical model alternates local window
attention blocks and one global block, then uses a classification head.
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


class WindowAttention(nn.Module):  # 只在局部窗口内做多头注意力
    def __init__(self, d_model: int = 64, n_heads: int = 4, window_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.window_size = window_size  # 窗口边长
        self.attn = nn.MultiheadAttention(  # 每个窗口独立注意力
            embed_dim=d_model,  # 宽度
            num_heads=n_heads,  # 头数
            batch_first=True,  # 输入 (B,N,D)
        )  # 结束 attention

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,H,W,C)
        B, H, W, C = x.shape  # 解包
        w = self.window_size  # 窗口大小
        assert H % w == 0 and W % w == 0, "H/W 必须能被窗口大小整除"  # 检查可切分
        windows = x.view(B, H // w, w, W // w, w, C)  # (B,nH,w,nW,w,C)
        windows = windows.permute(0, 1, 3, 2, 4, 5).contiguous()  # (B,nH,nW,w,w,C)
        windows = windows.view(-1, w * w, C)  # (B*nH*nW,w*w,C)
        out, _ = self.attn(windows, windows, windows, need_weights=False)  # 窗口内自注意力
        out = out.view(B, H // w, W // w, w, w, C)  # 还原窗口维度
        out = out.permute(0, 1, 3, 2, 4, 5).contiguous()  # (B,nH,w,nW,w,C)
        return out.view(B, H, W, C)  # (B,H,W,C)


class WindowBlock(nn.Module):  # 窗口注意力 + FFN 残差块
    def __init__(self, d_model: int = 64, n_heads: int = 4, window_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(d_model)  # 注意力前归一化
        self.attn = WindowAttention(d_model, n_heads, window_size)  # 局部窗口注意力
        self.norm2 = nn.LayerNorm(d_model)  # FFN 前归一化
        self.mlp = nn.Sequential(  # 逐 token FFN
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,H,W,C)
        x = x + self.attn(self.norm1(x))  # 窗口注意力残差
        x = x + self.mlp(self.norm2(x))  # FFN 残差
        return x  # (B,H,W,C)


class GlobalAttention(nn.Module):  # 所有 token 互相关注的全局注意力
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)  # 全局自注意力

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,H,W,C)
        B, H, W, C = x.shape  # 解包
        tokens = x.reshape(B, H * W, C)  # (B,N,C)
        out, _ = self.attn(tokens, tokens, tokens, need_weights=False)  # 全图注意力
        return out.reshape(B, H, W, C)  # 还原空间形状


class GlobalBlock(nn.Module):  # 全局注意力 + FFN 残差块
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(d_model)  # 归一化
        self.attn = GlobalAttention(d_model, n_heads)  # 全局注意力
        self.norm2 = nn.LayerNorm(d_model)  # 归一化
        self.mlp = nn.Sequential(  # FFN
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,H,W,C)
        x = x + self.attn(self.norm1(x))  # 全局注意力残差
        x = x + self.mlp(self.norm2(x))  # FFN 残差
        return x  # (B,H,W,C)


class MiniQwen2_5VL(nn.Module):  # 窗口注意力视觉 Transformer + 分类头
    def __init__(self, num_classes: int = 10, d_model: int = 64, n_heads: int = 4, n_window_layers: int = 2, window_size: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 8x8 网格
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, d_model))  # 可学习位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)  # 初始化
        self.window_blocks = nn.ModuleList(  # 多个局部窗口 block
            [WindowBlock(d_model, n_heads, window_size) for _ in range(n_window_layers)]  # 逐层构造
        )  # 结束 ModuleList
        self.global_block = GlobalBlock(d_model, n_heads)  # 最后一个 block 做全图交流
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.patch_embed(images)  # (B,64,d_model)
        tokens = tokens + self.pos_embed  # 加位置编码
        x = tokens.view(tokens.size(0), 8, 8, tokens.size(2))  # (B,8,8,C)
        for block in self.window_blocks:  # 局部窗口层
            x = block(x)  # (B,8,8,C)
        x = self.global_block(x)  # 全局交互
        pooled = x.mean(dim=(1, 2))  # 平均池化
        return self.head(self.norm(pooled))  # (B,num_classes)
