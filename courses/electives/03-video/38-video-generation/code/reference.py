"""Minimal readable reference for Video Diffusion Models (Ho et al., 2022).

This file is for reading, not for running the course experiment. It shows the
paper's core mechanism more directly than the toy in ``impl/core.py``:

* factorized space-time blocks: space-only 1x3x3 Conv3d + spatial attention +
  temporal attention with relative position biases;
* the dead-simple way to train images and videos jointly: disable the temporal
  attention (``use_temporal=False``);
* epsilon-prediction training loss;
* classifier-free guidance;
* reconstruction-guided conditional sampling (Eq. 7 of the paper).

It is not the official implementation, and it is deliberately small. Complete
training loops, data loaders and the full 3D U-Net live in the paper; the
runnable toy is ``impl/core.py`` + ``impl/run.py``.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for continuous time t in [0, 1]."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def cosine_schedule(num_steps: int, s: float = 0.008) -> tuple[torch.Tensor, torch.Tensor]:
    """Discrete cosine schedule: returns (betas, alphas_cumprod)."""
    steps = torch.arange(num_steps + 1, dtype=torch.float64) / num_steps
    f = torch.cos(((steps + s) / (1.0 + s)) * math.pi / 2.0) ** 2
    alpha_bar = (f / f[0]).clamp(1e-8, 1.0 - 1e-8)
    betas = (1.0 - alpha_bar[1:] / alpha_bar[:-1]).clamp(1e-8, 0.999)
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    return betas.float(), alphas_cumprod.float()


def q_sample(x0: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, alphas_cumprod: torch.Tensor) -> torch.Tensor:
    """Forward diffusion q(x_t | x_0) for a whole clip."""
    a = alphas_cumprod[t].view(-1, 1, 1, 1, 1)
    return a.sqrt() * x0 + (1.0 - a).sqrt() * eps


def vdm_loss(model: nn.Module, x0: torch.Tensor, cond: torch.Tensor | None, alphas_cumprod: torch.Tensor) -> torch.Tensor:
    """Simplified epsilon-prediction loss on one clip batch."""
    b = x0.shape[0]
    t_idx = torch.randint(0, alphas_cumprod.shape[0], (b,), device=x0.device)
    eps = torch.randn_like(x0)
    x_t = q_sample(x0, eps, t_idx, alphas_cumprod)
    t_cont = t_idx.float() / alphas_cumprod.shape[0]
    eps_pred = model(x_t, t_cont, cond)
    return F.mse_loss(eps_pred, eps)


def classifier_free_epsilon(
    model: nn.Module,
    x_t: torch.Tensor,
    t_cont: torch.Tensor,
    cond: torch.Tensor,
    w: float,
    uncond_cond: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine conditional and unconditional epsilon predictions."""
    eps_cond = model(x_t, t_cont, cond)
    eps_uncond = model(x_t, t_cont, uncond_cond)
    return (1.0 + w) * eps_cond - w * eps_uncond


class TemporalAttention(nn.Module):
    """Self-attention over frames; spatial positions are treated as batch."""

    def __init__(self, channels: int, num_heads: int, num_frames: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.num_frames = num_frames
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)
        self.rel_pos = nn.Parameter(torch.zeros(2 * num_frames - 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, H, W)
        b, c, f, h, w = x.shape
        tokens = x.permute(0, 3, 4, 2, 1).reshape(b * h * w, f, c)
        qkv = self.qkv(self.norm(tokens))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(b * h * w, f, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b * h * w, f, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b * h * w, f, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        idx = torch.arange(f, device=x.device)
        rel = idx[:, None] - idx[None, :] + (self.num_frames - 1)
        scores = scores + self.rel_pos[rel][None, None]
        attn = torch.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b * h * w, f, c)
        out = self.proj(out)
        out = (tokens + out).view(b, h, w, f, c)
        return out.permute(0, 4, 3, 1, 2)


class SpatialAttention(nn.Module):
    """Self-attention inside each frame; the frame axis is treated as batch."""

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, H, W)
        b, c, f, h, w = x.shape
        tokens = x.permute(0, 2, 3, 4, 1).reshape(b * f, h * w, c)
        h_norm = self.norm(tokens)
        attn_out, _ = self.attn(h_norm, h_norm, h_norm, need_weights=False)
        attn_out = attn_out.reshape(b, f, h, w, c).permute(0, 4, 1, 2, 3)
        return x + attn_out


class FactorizedBlock(nn.Module):
    """Space-only 3D conv residual block followed by temporal attention.

    ``use_temporal=False`` is exactly the switch the paper uses to train on
    independent images: each frame then behaves as its own video sample.
    """

    def __init__(self, channels: int, time_dim: int, num_heads: int, num_frames: int, use_temporal: bool = True) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * channels))
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.spatial_attn = SpatialAttention(channels, num_heads)
        self.temporal_attn = TemporalAttention(channels, num_heads, num_frames) if use_temporal else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, H, W); temb: (B, time_dim); Conv3d sees (1, 3, 3) kernels.
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.time_mlp(temb).chunk(2, dim=-1)
        h = h * (1.0 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        x = x + h
        x = self.spatial_attn(x)
        x = self.temporal_attn(x)
        return x


class FactorizedVideoDenoiser(nn.Module):
    """Small single-resolution factorized denoiser for reading.

    A real VDM has a U-Net encoder/decoder with spatial down/upsampling and
    skip connections; see Section 3 of the paper. This class keeps the
    space-time block and the conditioning interface, not the U-Net.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: int = 64,
        num_blocks: int = 2,
        time_dim: int = 256,
        cond_dim: int = 512,
        num_frames: int = 16,
        num_heads: int = 4,
        use_temporal: bool = True,
    ) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.cond_mlp = nn.Sequential(nn.Linear(cond_dim, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.in_conv = nn.Conv3d(in_channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.blocks = nn.ModuleList(
            [
                FactorizedBlock(channels, time_dim, num_heads, num_frames, use_temporal=use_temporal)
                for _ in range(num_blocks)
            ]
        )
        self.out_norm = nn.GroupNorm(8, channels)
        self.out_conv = nn.Conv3d(channels, in_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, C, F, H, W); t: continuous time (B,); cond: optional (B, cond_dim).
        temb = self.time_mlp(timestep_embedding(t, self.time_dim))
        if cond is not None:
            temb = temb + self.cond_mlp(cond)
        h = self.in_conv(x)
        for block in self.blocks:
            h = block(h, temb)
        return self.out_conv(F.silu(self.out_norm(h)))


def reconstruction_guided_x0_b(
    model: nn.Module,
    z_t: torch.Tensor,
    t_cont: torch.Tensor,
    cond: torch.Tensor | None,
    known_frames: torch.Tensor,
    alpha_t: float,
    w_r: float,
) -> torch.Tensor:
    """Compute the guided x0_b of Eq. (7) for known context frames.

    ``known_frames`` has shape (B, C, F_a, H, W); the model output is split
    into the known-frame part and the unknown-frame part. The gradient is taken
    with respect to the full ``z_t``, then the slice for the unknown frames is
    used, which is exactly the gradient with respect to z_t^b.
    """
    with torch.enable_grad():
        z_t = z_t.detach().requires_grad_(True)
        x0_hat = model(z_t, t_cont, cond)
        f_a = known_frames.shape[2]
        x0_a = x0_hat[:, :, :f_a]
        x0_b = x0_hat[:, :, f_a:]
        err = (known_frames - x0_a).pow(2).sum()
        grad = torch.autograd.grad(err, z_t)[0]
        return x0_b - 0.5 * w_r * alpha_t * grad[:, :, f_a:]


if __name__ == "__main__":
    # Optional smoke check: shapes only, no training.
    x = torch.randn(2, 3, 8, 16, 16)
    model = FactorizedVideoDenoiser(in_channels=3, channels=16, num_blocks=1, time_dim=32, cond_dim=32, num_frames=8, num_heads=2)
    t = torch.rand(2)
    y = model(x, t, torch.randn(2, 32))
    print("x", tuple(x.shape), "y", tuple(y.shape))
