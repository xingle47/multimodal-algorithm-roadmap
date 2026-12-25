"""Standalone reading reference for DETR's set-prediction machinery.

This is a compact companion to impl/core.py: box transforms, IoU/GIoU,
Hungarian matching, the Hungarian set loss and a small DETR model. It is
meant for reading and is not called by impl/run.py.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert normalized (cx, cy, w, h) boxes to (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU for (N,4) and (M,4) xyxy boxes -> (N,M)."""
    left = torch.maximum(a[:, None, :2], b[None, :, :2])
    right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (right - left).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-6)


def giou_elementwise(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise GIoU for (N,4) and (N,4) xyxy boxes -> (N,)."""
    left = torch.maximum(a[:, :2], b[:, :2])
    right = torch.minimum(a[:, 2:], b[:, 2:])
    wh = (right - left).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    union = area_a + area_b - inter
    iou = inter / union.clamp(min=1e-6)
    c_left = torch.minimum(a[:, :2], b[:, :2])
    c_right = torch.maximum(a[:, 2:], b[:, 2:])
    c_wh = (c_right - c_left).clamp(min=0)
    c_area = c_wh[:, 0] * c_wh[:, 1]
    return iou - (c_area - union) / c_area.clamp(min=1e-6)


def giou_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise GIoU for (N,4) and (M,4) xyxy boxes -> (N,M)."""
    n, m = a.shape[0], b.shape[0]
    a_flat = a[:, None, :].expand(n, m, 4).reshape(-1, 4)
    b_flat = b[None, :, :].expand(n, m, 4).reshape(-1, 4)
    return giou_elementwise(a_flat, b_flat).reshape(n, m)


def hungarian(cost: torch.Tensor) -> list[tuple[int, int]]:
    """Return an optimal assignment for a (Q,G) cost matrix with Q >= G."""
    c = cost.detach().cpu().numpy().astype(np.float64)
    n, m = c.shape
    if n < m:
        raise ValueError("need num_queries >= num_targets")
    padded = np.zeros((n, n), dtype=np.float64)
    padded[:, :m] = c
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = padded[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return [(int(p[j] - 1), j - 1) for j in range(1, m + 1)]


def set_loss(logits: torch.Tensor, boxes: torch.Tensor, target_classes: torch.Tensor, target_boxes: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Hungarian set loss for one image; logits (Q,C+1), boxes (Q,4) cxcywh."""
    num_queries = logits.shape[0]
    device = logits.device
    probabilities = logits.softmax(dim=-1)
    l1 = (boxes[:, None, :] - target_boxes[None, :, :]).abs().sum(dim=-1)
    giou = giou_pair(cxcywh_to_xyxy(boxes), cxcywh_to_xyxy(target_boxes))
    cost = -probabilities[:, target_classes] + 5.0 * l1 + 2.0 * (1.0 - giou)
    pairs = hungarian(cost)
    matched_queries = torch.tensor([pair[0] for pair in pairs], dtype=torch.long, device=device)
    matched_targets = torch.tensor([pair[1] for pair in pairs], dtype=torch.long, device=device)
    full_targets = torch.full((num_queries,), num_classes, dtype=torch.long, device=device)
    full_targets[matched_queries] = target_classes[matched_targets]
    weight = torch.ones(num_classes + 1, device=device)
    weight[num_classes] = 0.1
    ce = F.cross_entropy(logits, full_targets, weight=weight)
    box_l1 = F.l1_loss(boxes[matched_queries], target_boxes[matched_targets])
    box_giou = (1.0 - giou_elementwise(cxcywh_to_xyxy(boxes[matched_queries]), cxcywh_to_xyxy(target_boxes[matched_targets]))).mean()
    return ce + 5.0 * box_l1 + 2.0 * box_giou


class TinyDETR(nn.Module):
    """A small DETR: CNN backbone + Transformer encoder-decoder + object queries."""

    def __init__(self, num_classes: int = 3, d_model: int = 64, nhead: int = 4, num_queries: int = 6, image_size: int = 32) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, d_model, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        num_tokens = (image_size // 8) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, d_model))
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=False)
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=2)
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.class_head = nn.Linear(d_model, num_classes + 1)
        self.box_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 4))

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = images.shape[0]
        tokens = self.backbone(images).flatten(2).transpose(1, 2)
        memory = self.encoder(tokens + self.pos_embed)
        queries = self.query_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)
        hidden = self.decoder(queries, memory)
        return self.class_head(hidden), self.box_head(hidden).sigmoid()
