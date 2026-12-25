"""Readable reference implementation for course 34.

This is a self-contained, cleaned-up counterpart to ``impl/core.py``. It keeps
the mechanism the course cares about -- phoneme encoder, content-based
attention, an attention RNN, a decoder RNN, a reduction factor of two frames
per step, and a stop head -- while omitting the training loop and toy data.
It is not an official Tacotron implementation and is not meant to be run as
a benchmark. See ``code/SOURCES.md`` for upstream links.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ContentAttention(nn.Module):
    """Additive attention over encoder outputs (Tacotron-style decoder)."""

    def __init__(self, enc_dim: int, query_dim: int, attn_dim: int = 64) -> None:
        super().__init__()
        self.query = nn.Linear(query_dim, attn_dim)
        self.key = nn.Linear(enc_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.query(query).unsqueeze(1)
        k = self.key(memory)
        energies = self.score(torch.tanh(q + k)).squeeze(-1)
        if mask is not None:
            energies = energies.masked_fill(~mask, -1e9)
        weights = torch.softmax(energies, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)
        return context, weights


class TinyTacotron(nn.Module):
    """Character/phoneme -> mel-frame decoder with r frames per step."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int = 0,
        n_mels: int = 80,
        embedding_dim: int = 256,
        hidden: int = 256,
        reduction: int = 2,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.n_mels = n_mels
        self.reduction = reduction
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.encoder = nn.GRU(
            embedding_dim, hidden, batch_first=True, bidirectional=True
        )
        self.prenet = nn.Sequential(
            nn.Linear(n_mels, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention_rnn = nn.GRUCell(128, hidden)
        self.attention = ContentAttention(2 * hidden, hidden)
        self.decoder = nn.GRUCell(hidden + 2 * hidden, hidden)
        self.frame_head = nn.Linear(hidden, reduction * n_mels)
        self.stop_head = nn.Linear(hidden, 1)

    def encode(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        memory, _ = self.encoder(self.embedding(tokens))
        return memory, tokens.ne(self.pad_id)

    def _decode_step(
        self,
        previous_frame: torch.Tensor,
        attention_hidden: torch.Tensor,
        decoder_hidden: torch.Tensor,
        memory: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pre = self.prenet(previous_frame)
        attention_hidden = self.attention_rnn(pre, attention_hidden)
        context, weights = self.attention(attention_hidden, memory, mask)
        decoder_hidden = self.decoder(
            torch.cat([attention_hidden, context], dim=-1), decoder_hidden
        )
        frames = self.frame_head(decoder_hidden).view(
            -1, self.reduction, self.n_mels
        )
        stop_logit = self.stop_head(decoder_hidden)
        return attention_hidden, decoder_hidden, frames, stop_logit, weights

    def forward(
        self, tokens: torch.Tensor, decoder_inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher-forced pass; decoder_inputs is the shifted ground-truth mel."""
        memory, mask = self.encode(tokens)
        batch, steps = decoder_inputs.shape[:2]
        hidden = memory.size(-1) // 2
        attention_hidden = torch.zeros(batch, hidden, device=memory.device)
        decoder_hidden = torch.zeros(batch, hidden, device=memory.device)
        frame_list, stop_list, weight_list = [], [], []
        for step in range(steps):
            attention_hidden, decoder_hidden, frames, stop_logit, weights = (
                self._decode_step(
                    decoder_inputs[:, step, :],
                    attention_hidden,
                    decoder_hidden,
                    memory,
                    mask,
                )
            )
            frame_list.append(frames)
            stop_list.append(stop_logit.squeeze(-1))
            weight_list.append(weights)
        return (
            torch.stack(frame_list, dim=1),
            torch.stack(stop_list, dim=1),
            torch.stack(weight_list, dim=1),
        )

    @torch.no_grad()
    def generate(
        self, tokens: torch.Tensor, max_steps: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive inference: feed the last predicted frame back in."""
        memory, mask = self.encode(tokens)
        batch = memory.size(0)
        hidden = memory.size(-1) // 2
        attention_hidden = torch.zeros(batch, hidden, device=memory.device)
        decoder_hidden = torch.zeros(batch, hidden, device=memory.device)
        frame = torch.zeros(batch, self.n_mels, device=memory.device)
        frame_list, stop_list = [], []
        for _ in range(max_steps):
            attention_hidden, decoder_hidden, frames, stop_logit, _ = (
                self._decode_step(frame, attention_hidden, decoder_hidden, memory, mask)
            )
            frame_list.append(frames)
            stop_list.append(torch.sigmoid(stop_logit.squeeze(-1)))
            frame = frames[:, -1, :]
        return torch.stack(frame_list, dim=1), torch.stack(stop_list, dim=1)

    @staticmethod
    def teacher_inputs(target_frames: torch.Tensor) -> torch.Tensor:
        """Shift targets by one decoder step; first input is an all-zero frame."""
        inputs = torch.zeros_like(target_frames[:, :, 0, :])
        inputs[:, 1:, :] = target_frames[:, :-1, -1, :]
        return inputs

    @staticmethod
    def loss(
        predicted_frames: torch.Tensor,
        stop_logits: torch.Tensor,
        target_frames: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """L1 frame loss plus binary cross-entropy for the stop head."""
        steps = target_frames.size(1)
        valid = (
            torch.arange(steps, device=target_frames.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        mask = valid[:, :, None, None].to(target_frames.dtype)
        frame_loss = ((predicted_frames - target_frames).abs() * mask).sum()
        frame_loss = frame_loss / (
            mask.sum() * predicted_frames.size(2) * predicted_frames.size(3)
        )
        stop_target = torch.zeros_like(stop_logits)
        stop_target.scatter_(1, (lengths - 1).unsqueeze(1), 1.0)
        stop_loss = F.binary_cross_entropy_with_logits(stop_logits, stop_target)
        return frame_loss + 0.5 * stop_loss
