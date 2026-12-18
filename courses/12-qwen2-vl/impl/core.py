"""A tiny Qwen2-VL style M-RoPE vision Transformer.

Qwen2-VL uses Multimodal RoPE (M-RoPE): the rotary position embedding is
split into temporal, height and width parts. For an image the temporal
coordinate is constant while height/width follow the patch grid.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class MRoPE(nn.Module):  # 把旋转位置编码拆成时间/行/列三部分
    def __init__(self, head_dim: int = 64, sections: tuple[int, int, int] = (16, 24, 24), base: float = 10000.0) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert sum(sections) == head_dim, "三个 section 的长度之和必须等于 head_dim"  # 检查维度
        self.head_dim = head_dim  # 每个头的维度
        self.sections = sections  # 三段的维度
        self.base = base  # RoPE 的频率底数

    def _apply_rotary(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:  # x: (B,H,N,D)，positions: (B,N,3)
        parts = torch.split(x, self.sections, dim=-1)  # 拆成 t/h/w 三段
        outputs = []  # 每段旋转后的结果
        for idx, size in enumerate(self.sections):  # 遍历三段
            pos = positions[..., idx].to(x.dtype).unsqueeze(-1)  # (B,N,1) 的该轴坐标
            inv = 1.0 / (self.base ** (torch.arange(0, size, 2, device=x.device, dtype=x.dtype) / size))  # 该段的频率
            freqs = pos * inv  # (B,N,size/2)
            emb = torch.cat([freqs, freqs], dim=-1)  # (B,N,size)：两半用相同角度
            cos = torch.cos(emb).unsqueeze(1)  # (B,1,N,size)
            sin = torch.sin(emb).unsqueeze(1)  # (B,1,N,size)
            part = parts[idx]  # (B,H,N,size)
            rotated_half = torch.cat(  # 把该段的前后两半交换并取负
                [-part[..., size // 2 :], part[..., : size // 2]], dim=-1  # 标准 rotate_half
            )  # 结束交换
            outputs.append(part * cos + rotated_half * sin)  # 旋转
        return torch.cat(outputs, dim=-1)  # (B,H,N,D)

    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):  # 同时旋转 Q 和 K
        return self._apply_rotary(q, positions), self._apply_rotary(k, positions)  # 返回旋转后的 Q/K


class PatchEmbed(nn.Module):  # 8x8 patch 投影，32x32 图变成 4x4 个 token
    def __init__(self, d_model: int = 128, patch_size: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 4x4 输出

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.proj(images)  # (B,D,4,4)
        return tokens.flatten(2).transpose(1, 2)  # (B,16,D)


class MRoPEAttention(nn.Module):  # 使用 M-RoPE 的多头自注意力
    def __init__(self, d_model: int = 128, n_heads: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.n_heads = n_heads  # 头数
        self.head_dim = d_model // n_heads  # 每个头维度，128/2=64
        self.scale = self.head_dim ** -0.5  # 缩放系数
        self.qkv = nn.Linear(d_model, d_model * 3)  # QKV 一次投影
        self.proj = nn.Linear(d_model, d_model)  # 输出投影
        self.mrope = MRoPE(self.head_dim)  # M-RoPE，默认 sections=(16,24,24)
        self.softmax = nn.Softmax(dim=-1)  # softmax 层

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:  # x: (B,N,C)
        B, N, C = x.shape  # 解包
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)  # (B,N,3,H,D)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3,B,H,N,D)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 分别取 Q/K/V
        q, k = self.mrope(q, k, positions)  # 给 Q/K 加 M-RoPE
        attn = q @ k.transpose(-2, -1) * self.scale  # (B,H,N,N)
        attn = self.softmax(attn)  # 注意力权重
        out = attn @ v  # 聚合 V
        out = out.transpose(1, 2).reshape(B, N, C)  # 合并头
        return self.proj(out)  # 输出投影


class MRoPEBlock(nn.Module):  # 注意力 + FFN 残差块
    def __init__(self, d_model: int = 128, n_heads: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(d_model)  # 注意力前归一化
        self.attn = MRoPEAttention(d_model, n_heads)  # M-RoPE 注意力
        self.norm2 = nn.LayerNorm(d_model)  # FFN 前归一化
        self.mlp = nn.Sequential(  # 前馈
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:  # x: (B,N,C)
        x = x + self.attn(self.norm1(x), positions)  # 注意力残差
        x = x + self.mlp(self.norm2(x))  # FFN 残差
        return x  # (B,N,C)


class MiniQwen2VL(nn.Module):  # M-RoPE 视觉 Transformer + 分类头
    def __init__(self, num_classes: int = 10, d_model: int = 128, n_heads: int = 2, n_layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(d_model)  # 图像 token
        self.blocks = nn.ModuleList(  # 堆叠 M-RoPE block
            [MRoPEBlock(d_model, n_heads) for _ in range(n_layers)]  # n_layers 个 block
        )  # 结束 ModuleList
        positions = torch.zeros(16, 3, dtype=torch.long)  # 4x4 个图像 token 的三轴位置
        rows = torch.arange(4).repeat_interleave(4)  # 每个 token 的行坐标
        cols = torch.arange(4).repeat(4)  # 每个 token 的列坐标
        positions[:, 1] = rows  # 高度维
        positions[:, 2] = cols  # 宽度维
        self.register_buffer("positions", positions, persistent=False)  # 时间维保持 0
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, num_classes)  # 分类头

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        x = self.patch_embed(images)  # (B,16,d_model)
        B = x.size(0)  # batch 大小
        positions = self.positions.unsqueeze(0).expand(B, -1, -1)  # (B,16,3)
        for block in self.blocks:  # 逐层
            x = block(x, positions)  # 通过 M-RoPE 注意力
        x = x.mean(dim=1)  # 所有 token 平均池化
        return self.head(self.norm(x))  # (B,num_classes)
