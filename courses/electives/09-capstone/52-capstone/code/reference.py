"""A compact VILA-style autoregressive VLM reference (not the lab entry point).

This file is meant to be read, not used for large-scale training.  It mirrors
the three VILA pieces: a frozen vision tower, a projector, and an
autoregressive language model.  Images are prepended as visual tokens; the
language model then predicts text tokens with a causal mask.

Differences from the paper: the vision tower is a small randomly initialized
ViT-like encoder instead of a pretrained CLIP ViT-L/14-336, the LLM is tiny,
and this example handles one image prefix rather than packed interleaved
documents.  VILA's frozen-LLM vs. trainable-LLM and frozen-projector stages
are represented by ``set_trainable_stage``.
"""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class VilaConfig:
    """Small configuration that keeps the reference runnable on a CPU."""

    image_size: int = 64
    patch_size: int = 16
    vision_dim: int = 64
    vision_layers: int = 1
    vision_heads: int = 4
    llm_dim: int = 64
    llm_layers: int = 1
    llm_heads: int = 4
    vocab_size: int = 32
    max_seq_len: int = 32


class PatchVisionTower(nn.Module):
    """A small CLIP-ViT-like patch encoder; the real VILA uses a frozen CLIP."""

    def __init__(self, config: VilaConfig) -> None:
        super().__init__()
        assert config.image_size % config.patch_size == 0
        grid = config.image_size // config.patch_size
        self.patch_embed = nn.Conv2d(
            3,
            config.vision_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        self.position = nn.Parameter(torch.zeros(1, grid * grid, config.vision_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=config.vision_dim,
            nhead=config.vision_heads,
            dim_feedforward=2 * config.vision_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=config.vision_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(config.vision_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(pixel_values)
        tokens = tokens.flatten(2).transpose(1, 2)
        tokens = tokens + self.position
        tokens = self.encoder(tokens)
        return self.norm(tokens)


class VilaForCausalLM(nn.Module):
    """Visual tokens + text tokens -> autoregressive logits for the text part."""

    def __init__(self, config: VilaConfig) -> None:
        super().__init__()
        self.config = config
        self.vision = PatchVisionTower(config)
        self.projector = nn.Linear(config.vision_dim, config.llm_dim)

        self.token_embedding = nn.Embedding(config.vocab_size, config.llm_dim)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.llm_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=config.llm_dim,
            nhead=config.llm_heads,
            dim_feedforward=2 * config.llm_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.language = nn.TransformerEncoder(
            layer,
            num_layers=config.llm_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(config.llm_dim)
        self.lm_head = nn.Linear(config.llm_dim, config.vocab_size, bias=False)

    @staticmethod
    def causal_mask(length: int, device: torch.device) -> torch.Tensor:
        """Upper-triangular True mask: True means attention is forbidden."""
        return torch.triu(
            torch.ones(length, length, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        visual_tokens = self.vision(pixel_values)
        projected_visual_tokens = self.projector(visual_tokens)

        text_tokens = self.token_embedding(input_ids)
        sequence = torch.cat([projected_visual_tokens, text_tokens], dim=1)
        assert sequence.shape[1] <= self.config.max_seq_len
        positions = torch.arange(sequence.shape[1], device=sequence.device).unsqueeze(0)
        sequence = sequence + self.position_embedding(positions)

        mask = self.causal_mask(sequence.shape[1], sequence.device)
        hidden = self.language(sequence, mask=mask)
        hidden = self.final_norm(hidden)

        text_hidden = hidden[:, projected_visual_tokens.shape[1] :, :]
        return self.lm_head(text_hidden)


def next_token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Compute causal next-token cross entropy on text positions only."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


def set_trainable_stage(model: VilaForCausalLM, stage: str) -> None:
    """Approximate VILA's controllable trainable-module comparisons.

    stage="projector": freeze vision and LLM, train only the projector.
    stage="pretrain": freeze vision, train projector + LLM.
    stage="sft": same module set as pretrain here; VILA keeps the vision tower
    frozen and changes the data/instruction objective for SFT.
    """
    for parameter in model.parameters():
        parameter.requires_grad = True

    if stage == "projector":
        for parameter in model.vision.parameters():
            parameter.requires_grad = False
        for parameter in model.language.parameters():
            parameter.requires_grad = False
        for parameter in model.token_embedding.parameters():
            parameter.requires_grad = False
        for parameter in model.position_embedding.parameters():
            parameter.requires_grad = False
        for parameter in model.final_norm.parameters():
            parameter.requires_grad = False
        for parameter in model.lm_head.parameters():
            parameter.requires_grad = False
    elif stage in {"pretrain", "sft"}:
        for parameter in model.vision.parameters():
            parameter.requires_grad = False
    else:
        raise ValueError(f"unknown stage: {stage}")


if __name__ == "__main__":
    torch.manual_seed(0)
    config = VilaConfig()
    model = VilaForCausalLM(config)
    images = torch.randn(2, 3, config.image_size, config.image_size)
    input_ids = torch.randint(0, config.vocab_size, (2, 6))
    labels = input_ids.clone()
    labels[:, 0] = -100
    logits = model(images, input_ids)
    loss = next_token_loss(logits, labels)
    print("logits_shape:", tuple(logits.shape))
    print("loss:", float(loss.detach()))
    set_trainable_stage(model, "projector")
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    print("projector_stage_trainable:", trainable)
