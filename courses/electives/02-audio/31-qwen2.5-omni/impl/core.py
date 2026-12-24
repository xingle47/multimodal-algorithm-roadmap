"""A tiny Qwen2.5-Omni style TMRoPE multimodal encoder.

Qwen2.5-Omni aligns text, audio and video frames in a shared time axis using
TMRoPE (temporal + height + width rotary positions). This lab implements a
small 3D rotary attention block and a tiny CIFAR-derived multimodal classifier.
"""

from __future__ import annotations  # 延迟类型注解求值
import math  # 缩放点积
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class TMRoPE(nn.Module):  # 3D 时间/高/宽 RoPE
    def __init__(self, head_dim: int = 16, theta: float = 10000.0, n_axes=(4, 2, 2)) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert sum(n_axes) == head_dim // 2, "频率轴数量必须等于 head_dim/2"  # 检查
        freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))  # 每对频率
        self.register_buffer("freq", freq)  # 频率
        axis_index = torch.cat([torch.full((count,), axis, dtype=torch.long) for axis, count in enumerate(n_axes)])  # t/h/w 轴索引
        self.register_buffer("axis_index", axis_index)  # 注册轴索引

    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:  # x: (B,H,S,D)，positions: (B,S,3)
        pos = positions[..., self.axis_index]  # (B,S,D/2)，按轴选择时间/高/宽坐标
        angles = pos.to(x.dtype) * self.freq  # (B,S,D/2)
        cos = angles.cos().unsqueeze(1)  # (B,1,S,D/2)
        sin = angles.sin().unsqueeze(1)  # (B,1,S,D/2)
        x1, x2 = x.chunk(2, dim=-1)  # 前后两半配对
        out1 = x1 * cos - x2 * sin  # 旋转第一半
        out2 = x1 * sin + x2 * cos  # 旋转第二半
        return torch.cat([out1, out2], dim=-1)  # (B,H,S,D)


class RoPEBlock(nn.Module):  # 带 3D RoPE 的 Transformer block
    def __init__(self, d_model: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.n_heads = n_heads  # 头数
        self.head_dim = d_model // n_heads  # 每头维度
        self.norm1 = nn.LayerNorm(d_model)  # pre-norm
        self.qkv = nn.Linear(d_model, d_model * 3)  # Q/K/V 投影
        self.out_proj = nn.Linear(d_model, d_model)  # 输出投影
        self.norm2 = nn.LayerNorm(d_model)  # FFN 前 norm
        self.mlp = nn.Sequential(  # 前馈
            nn.Linear(d_model, d_model * 2),  # 升维
            nn.GELU(),  # 激活
            nn.Linear(d_model * 2, d_model),  # 降维
        )  # 结束 MLP
        self.dropout = nn.Dropout(0.1)  # 残差 dropout

    def forward(self, x: torch.Tensor, rope: TMRoPE, positions: torch.Tensor) -> torch.Tensor:  # x: (B,S,D)
        B, S, D = x.shape  # 形状
        y = self.norm1(x)  # 归一化
        qkv = self.qkv(y).view(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)  # (3,B,H,S,hd)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 拆出 Q/K/V
        q = rope.apply(q, positions)  # Q 施加 TMRoPE
        k = rope.apply(k, positions)  # K 施加 TMRoPE
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B,H,S,S)
        attn = scores.softmax(dim=-1)  # 注意力
        out = (attn @ v).transpose(1, 2).reshape(B, S, D)  # (B,S,D)
        x = x + self.dropout(self.out_proj(out))  # 残差
        x = x + self.dropout(self.mlp(self.norm2(x)))  # FFN 残差
        return x  # 返回


class MiniQwen25Omni(nn.Module):  # TMRoPE 多模态分类器
    def __init__(self, text_vocab_size: int, audio_dim: int = 16, d_model: int = 64, n_heads: int = 4, n_frames: int = 4, patch_size: int = 8) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.n_frames = n_frames  # 帧数
        self.patch_size = patch_size  # patch 大小
        self.patches_per_frame = (32 // patch_size) ** 2  # 每帧 patch 数
        self.frame_encoder = nn.Conv2d(3, d_model, kernel_size=patch_size, stride=patch_size)  # 32x32 -> 4x4
        self.frame_norm = nn.LayerNorm(d_model)  # 帧 token 归一化
        self.audio_encoder = nn.Sequential(  # 音频帧编码
            nn.Linear(audio_dim, d_model),  # 音频 16 维 -> D
            nn.GELU(),  # 激活
            nn.Linear(d_model, d_model),  # 输出 D
        )  # 结束音频编码器
        self.text_embedding = nn.Embedding(text_vocab_size, d_model)  # 文本 prompt 字符 embedding
        self.modality_embedding = nn.Embedding(3, d_model)  # text/audio/video 类型 embedding
        self.rope = TMRoPE(d_model // n_heads, 10000.0, (4, 2, 2))  # 最小 TMRoPE
        self.blocks = nn.ModuleList([RoPEBlock(d_model, n_heads) for _ in range(2)])  # 两个 RoPE block
        self.norm = nn.LayerNorm(d_model)  # 输出归一化
        self.head = nn.Linear(d_model, 10)  # 分类头

    def forward(self, frames: torch.Tensor, audio: torch.Tensor, prompt_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:  # 返回分类 logits
        B, T, C, H, W = frames.shape  # (B,T,3,32,32)
        frame_tokens = self.frame_encoder(frames.reshape(B * T, C, H, W))  # (B*T,D,4,4)
        frame_tokens = self.frame_norm(frame_tokens.flatten(2).transpose(1, 2))  # (B*T,16,D)
        video = frame_tokens.view(B, T, self.patches_per_frame, -1)  # (B,T,16,D)
        Bf = B  # batch
        video = video + self.modality_embedding(torch.full((Bf, T, self.patches_per_frame), 2, dtype=torch.long, device=frames.device))  # 视频类型
        audio_tokens = self.audio_encoder(audio) + self.modality_embedding(torch.full((Bf, T), 1, dtype=torch.long, device=frames.device))  # 音频类型
        text_tokens = self.text_embedding(prompt_ids) + self.modality_embedding(torch.zeros_like(prompt_ids))  # 文本类型
        parts = [text_tokens]  # 序列先放文本
        for i in range(T):  # 按时间交错音频帧和视频帧
            parts.append(audio_tokens[:, i : i + 1, :])  # 第 i 帧音频
            parts.append(video[:, i, :, :])  # 第 i 帧视觉 patch
        sequence = torch.cat(parts, dim=1)  # (B,S,D)
        for block in self.blocks:  # 逐层
            sequence = block(sequence, self.rope, positions)  # 施加 TMRoPE
        sequence = self.norm(sequence)  # 归一化
        pooled = sequence.mean(dim=1)  # 平均池化
        return self.head(pooled)  # (B,10)
