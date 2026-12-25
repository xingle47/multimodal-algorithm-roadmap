"""A miniature ControlNet for reading (course 27).

This is an independent, readable PyTorch sketch, not the official
implementation. It mirrors the paper's mechanism on a tiny pixel-space U-Net:

* lock the base U-Net;
* copy its encoder + middle block as a trainable branch;
* inject the condition through a zero convolution into the copy;
* send the copy's outputs through zero convolutions into the locked decoder.

Every zero convolution starts at exactly zero, so at initialization the
conditioned model equals the locked base. The paper uses 512x512 RGB images
and a 64x64 latent of Stable Diffusion; this toy keeps RGB tensors at their
input resolution and can be smoke-tested on CPU.

The course lab (impl/) does not import this file; see code/SOURCES.md for
the upstream sources.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
import torch.nn.functional as F


def zero_module(module: nn.Module) -> nn.Module:
    """Zero the weights and biases of a module (a 'zero convolution')."""
    for parameter in module.parameters():
        nn.init.zeros_(parameter)
    return module


def cfg_combine(
    eps_cond: torch.Tensor, eps_uncond: torch.Tensor, scale: float
) -> torch.Tensor:
    """Classifier-free guidance: eps_u + s * (eps_c - eps_u)."""
    return eps_uncond + scale * (eps_cond - eps_uncond)


class ResBlock(nn.Module):
    """ResNet block with a time-embedding FiLM-like additive term."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.relu(self.norm1(x)))
        h = h + self.time(t_emb)[:, :, None, None]
        h = self.conv2(F.relu(self.norm2(h)))
        return h + self.skip(x)


class Encoder(nn.Module):
    """The part of the U-Net that ControlNet copies (encoder + middle)."""

    def __init__(self, ch: int = 32, ch2: int = 64, time_dim: int = 64) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, ch, 3, padding=1)
        self.down1 = ResBlock(ch, ch, time_dim)
        self.downsample = nn.Conv2d(ch, ch2, 3, stride=2, padding=1)
        self.down2 = ResBlock(ch2, ch2, time_dim)
        self.mid = ResBlock(ch2, ch2, time_dim)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
        h1 = self.down1(self.stem(x), t_emb)  # (B, ch, H, W)
        h2 = self.down2(self.downsample(h1), t_emb)  # (B, ch2, H/2, W/2)
        middle = self.mid(h2, t_emb)  # (B, ch2, H/2, W/2)
        return h1, middle


class Decoder(nn.Module):
    """Skip-connected decoder; receives the control features at h1 and middle."""

    def __init__(self, ch: int = 32, ch2: int = 64, time_dim: int = 64) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(ch2, ch, 3, stride=2, padding=1, output_padding=1)
        self.block = ResBlock(2 * ch, ch, time_dim)
        self.head = nn.Conv2d(ch, 3, 3, padding=1)

    def forward(self, h1: torch.Tensor, middle: torch.Tensor, t_emb: torch.Tensor):
        x = self.up(middle)  # (B, ch, H, W)
        x = torch.cat([x, h1], dim=1)  # (B, 2*ch, H, W)
        x = self.block(x, t_emb)
        return self.head(x)  # (B, 3, H, W)


class TinyUNet(nn.Module):
    """The locked base denoiser: encoder + skip-connected decoder."""

    def __init__(self, ch: int = 32, ch2: int = 64, time_dim: int = 64) -> None:
        super().__init__()
        self.encoder = Encoder(ch, ch2, time_dim)
        self.decoder = Decoder(ch, ch2, time_dim)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, control_features=None):
        h1, middle = self.encoder(x, t_emb)
        if control_features is not None:
            c_h1, c_middle = control_features
            h1 = h1 + c_h1  # add control features at the skip connection
            middle = middle + c_middle  # and at the middle block
        return self.decoder(h1, middle, t_emb)


class TinyControlNet(nn.Module):
    """Frozen base + trainable encoder copy + zero convolutions."""

    def __init__(
        self,
        base: TinyUNet,
        ch: int = 32,
        ch2: int = 64,
        time_dim: int = 64,
        cond_ch: int = 3,
    ) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)  # lock the pretrained base

        # Tiny condition encoder. The paper uses four 4x4 conv layers with
        # stride 2 (16/32/64/128 channels) to map a 512x512 condition image
        # to 64x64. This toy keeps the input resolution instead.
        self.cond_encoder = nn.Sequential(
            nn.Conv2d(cond_ch, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 3, 1),  # match the RGB channels of the toy input
        )

        # Trainable copy of the encoder + middle block (not the decoder).
        self.control_encoder = copy.deepcopy(base.encoder)
        for parameter in self.control_encoder.parameters():
            parameter.requires_grad_(True)

        # Three zero convolutions: condition injection, skip/middle output.
        self.zero_cond = zero_module(nn.Conv2d(3, 3, 1))
        self.zero_h1 = zero_module(nn.Conv2d(ch, ch, 1))
        self.zero_middle = zero_module(nn.Conv2d(ch2, ch2, 1))

    def forward(
        self, x: torch.Tensor, t_emb: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        cond_feat = self.cond_encoder(cond)
        cond_feat = self.zero_cond(cond_feat)  # zero at initialization
        h1, middle = self.control_encoder(x + cond_feat, t_emb)
        h1 = self.zero_h1(h1)  # zero at initialization
        middle = self.zero_middle(middle)  # zero at initialization
        return self.base(x, t_emb, control_features=(h1, middle))


def trainable_parameters(model: nn.Module):
    """Parameters that receive gradients (base weights are excluded)."""
    return [p for p in model.parameters() if p.requires_grad]


if __name__ == "__main__":
    torch.manual_seed(0)
    base = TinyUNet()
    controlnet = TinyControlNet(base)
    x = torch.randn(2, 3, 64, 64)
    t_emb = torch.randn(2, 64)
    cond = torch.randn(2, 3, 64, 64)
    base_out = base(x, t_emb)
    ctrl_out = controlnet(x, t_emb, cond)
    print("base_out", tuple(base_out.shape))
    print("ctrl_out", tuple(ctrl_out.shape))
    print("max_abs_diff_at_init", (base_out - ctrl_out).abs().max().item())
    print("trainable_params", sum(p.numel() for p in trainable_parameters(controlnet)))
