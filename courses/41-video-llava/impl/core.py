"""A tiny Video-LLaVA style shared-projector image/video encoder.

Video-LLaVA reasons over images and videos with a unified visual
representation. This lab sends a CIFAR image and a 4-frame pseudo video
through separate patch encoders into the same projector, with temporal
position embeddings for video tokens.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class MiniVideoLLaVA(nn.Module):  # 图像/视频双输入 + 共享 projector
    def __init__(self, d_model: int = 64, n_frames: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.d_model = d_model  # 维度
        self.n_frames = n_frames  # 伪视频帧数
        self.image_patch = nn.Conv2d(3, d_model, kernel_size=4, stride=4)  # 图像：32x32 -> 8x8=64 tokens
        self.video_patch = nn.Conv2d(3, d_model, kernel_size=8, stride=8)  # 视频：每帧 32x32 -> 4x4=16 tokens
        self.time_embedding = nn.Embedding(n_frames, d_model)  # 帧时间位置编码
        self.image_norm = nn.LayerNorm(d_model)  # 图像 token 归一化
        self.video_norm = nn.LayerNorm(d_model)  # 视频 token 归一化
        self.projector = nn.Sequential(  # 图像/视频共享 projector
            nn.Linear(d_model, d_model),  # 映射
            nn.GELU(),  # 激活
            nn.Linear(d_model, d_model),  # 输出视觉-语言维度
        )  # 结束 projector
        self.head = nn.Linear(d_model, 10)  # 共享分类头

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        tokens = self.image_patch(images)  # (B,D,8,8)
        tokens = tokens.flatten(2).transpose(1, 2)  # (B,64,D)
        return self.image_norm(tokens)  # (B,64,D)

    def encode_video(self, videos: torch.Tensor) -> torch.Tensor:  # videos: (B,T,3,32,32)
        B, T, C, H, W = videos.shape  # 解包
        tokens = self.video_patch(videos.reshape(B * T, C, H, W))  # (B*T,D,4,4)
        tokens = tokens.flatten(2).transpose(1, 2).view(B, T, 16, self.d_model)  # (B,T,16,D)
        time = self.time_embedding(torch.arange(T, device=videos.device)).view(1, T, 1, self.d_model)  # (1,T,1,D)
        tokens = self.video_norm(tokens + time)  # 加时间位置并归一化
        return tokens.reshape(B, T * 16, self.d_model)  # (B,64,D)，与图像 token 数一致

    def project(self, tokens: torch.Tensor) -> torch.Tensor:  # 共享投影
        return self.projector(tokens)  # (B,64,D)

    def forward_image(self, images: torch.Tensor):  # 图像分支
        tokens = self.encode_image(images)  # (B,64,D)
        projected = self.project(tokens)  # (B,64,D)
        logits = self.head(projected.mean(dim=1))  # (B,10)
        return logits, tokens, projected  # 返回

    def forward_video(self, videos: torch.Tensor):  # 视频分支
        tokens = self.encode_video(videos)  # (B,64,D)
        projected = self.project(tokens)  # 共享 projector
        logits = self.head(projected.mean(dim=1))  # (B,10)
        return logits, tokens, projected  # 返回
