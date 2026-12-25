"""Readable reference implementation for the multimodal web-agent lesson.

This is a condensed companion to impl/core.py. It builds a synthetic four-tile
web page, a factorized policy with tool/click/stop heads, a behavior-cloning
loss, and a greedy agent loop. It is teaching code, not VisualWebArena, and it
does not use the network. Run from the repository root:

    python courses/electives/05-3d-embodied-agent/48-multimodal-agent/code/reference.py
"""

import torch
from torch import nn
from torch.nn import functional as F

TILE = 12  # 每个商品图块 12x12 像素
SLOTS = 4  # 结果页的图块数
KEYWORDS = ["lamp", "mug", "chair", "shoes", "shirt", "book"]  # 工具参数词表
COLOR_RGB = torch.tensor(  # 4 种颜色，形状 (4,3)
    [[0.90, 0.10, 0.10], [0.10, 0.30, 0.90], [0.10, 0.70, 0.20], [0.95, 0.80, 0.10]]
)
HIDDEN = 48  # 文本和视觉特征的维度
NUM_TYPES = 3  # action type: 0=tool, 1=click, 2=stop

_grid = torch.linspace(-1.0, 1.0, TILE)  # 像素坐标
_gy, _gx = torch.meshgrid(_grid, _grid, indexing="ij")  # y/x 坐标网格
_shape_masks = torch.stack(  # 三种形状的二值掩码
    [
        _gx**2 + _gy**2 <= 0.55,  # circle
        (_gx.abs() <= 0.6) & (_gy.abs() <= 0.6),  # square
        (_gy >= -0.8) & (_gy <= 0.8) & (_gx.abs() <= (0.8 - _gy) * 0.9),  # triangle
    ]
).float()


def render(specs: torch.Tensor) -> torch.Tensor:
    """specs: (B, S, 2) color/shape ids -> RGB images (B, S, 3, TILE, TILE)."""
    masks = _shape_masks[specs[..., 1].long()].unsqueeze(2)  # (B,S,1,TILE,TILE)
    colors = COLOR_RGB[specs[..., 0].long()].unsqueeze(-1).unsqueeze(-1)  # (B,S,3,1,1)
    return torch.ones_like(colors) * (1.0 - masks) + colors * masks


def make_batch(num_tasks: int, seed: int) -> dict[str, torch.Tensor]:
    """Generate instructions and four visually-deceptive tiles per task."""
    g = torch.Generator().manual_seed(seed)
    keyword = torch.randint(0, len(KEYWORDS), (num_tasks,), generator=g)
    color = torch.randint(0, len(COLOR_RGB), (num_tasks,), generator=g)
    shape = torch.randint(0, 3, (num_tasks,), generator=g)
    target = torch.stack([color, shape], dim=-1)  # 目标图块
    same_color = torch.stack([color, (shape + 1) % 3], dim=-1)  # 只共享颜色
    same_shape = torch.stack([(color + 1) % len(COLOR_RGB), shape], dim=-1)  # 只共享形状
    neither = torch.stack([(color + 2) % len(COLOR_RGB), (shape + 2) % 3], dim=-1)  # 都不同
    base = torch.stack([target, same_color, same_shape, neither], dim=1)  # (N,4,2)
    perm = torch.argsort(torch.rand(num_tasks, SLOTS, generator=g), dim=1)  # 随机打乱槽位
    specs = torch.gather(base, 1, perm.unsqueeze(-1).expand(-1, -1, 2))  # (N,4,2)
    target_slot = (perm == 0).long().argmax(dim=1)  # 目标所在槽位
    tokens = torch.stack([keyword, color + len(KEYWORDS), shape + len(KEYWORDS) + 4], dim=-1)
    return {"tokens": tokens, "images": render(specs), "keyword": keyword, "target_slot": target_slot}


class TextEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(len(KEYWORDS) + 4 + 3, 8)  # 13 tokens × 8 dim
        self.proj = nn.Sequential(nn.Linear(3 * 8, HIDDEN), nn.ReLU())  # 3 fields -> 48

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(self.embedding(tokens).reshape(tokens.shape[0], -1))


class TileEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(  # 12x12 -> 6x6 -> 3x3
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(nn.Linear(32 * 3 * 3, HIDDEN), nn.ReLU())

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        b, s = images.shape[:2]
        x = self.conv(images.reshape(b * s, 3, TILE, TILE)).reshape(b * s, -1)
        return self.head(x).reshape(b, s, HIDDEN)


class Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.text = TextEncoder()
        self.tile = TileEncoder()
        self.slot = nn.Embedding(SLOTS, HIDDEN)
        self.type_head = nn.Sequential(nn.Linear(HIDDEN + 1, 32), nn.ReLU(), nn.Linear(32, NUM_TYPES))
        self.tool_head = nn.Linear(HIDDEN, len(KEYWORDS))
        self.click_head = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))

    def forward(self, tokens: torch.Tensor, images: torch.Tensor, has_results: torch.Tensor, vision: bool = True):
        text = self.text(tokens)  # (B, H)
        tiles = self.tile(images) if vision else torch.zeros(tokens.shape[0], SLOTS, HIDDEN)
        tiles = (tiles * has_results[:, None, None]) + self.slot.weight.unsqueeze(0)
        type_logits = self.type_head(torch.cat([text, has_results.unsqueeze(-1)], dim=-1))
        tool_logits = self.tool_head(text)
        expanded_text = text.unsqueeze(1).expand(-1, SLOTS, -1)
        click_logits = self.click_head(torch.cat([expanded_text, tiles], dim=-1)).squeeze(-1)
        return type_logits, tool_logits, click_logits


def bc_loss(policy: Policy, batch: dict[str, torch.Tensor], vision: bool, tools: bool):
    tokens, images = batch["tokens"], batch["images"]
    b = tokens.shape[0]
    home = torch.zeros(b)
    results = torch.ones(b)
    type0, tool0, _ = policy(tokens, images, home, vision)  # 首页
    target_type0 = torch.full((b,), 0 if tools else 2, dtype=torch.long)
    loss_type0 = F.cross_entropy(type0, target_type0)  # 类型：tool 或 stop
    loss_search = F.cross_entropy(tool0, batch["keyword"]) if tools else torch.zeros(())
    type1, _, click1 = policy(tokens, images, results, vision)  # 结果页
    loss_type1 = F.cross_entropy(type1, torch.ones(b, dtype=torch.long))  # 类型：click
    loss_click = F.cross_entropy(click1, batch["target_slot"])  # 视觉 grounding
    return loss_type0 + loss_type1 + loss_search + loss_click


@torch.no_grad()
def rollout(policy: Policy, data: dict[str, torch.Tensor], vision: bool, tools: bool, max_steps: int = 4):
    """Greedy agent loop; the state machine is inlined for brevity."""
    n = data["keyword"].shape[0]
    success = reached = 0
    for i in range(n):
        tokens = data["tokens"][i : i + 1]
        images = data["images"][i : i + 1]
        keyword, target = int(data["keyword"][i]), int(data["target_slot"][i])
        has_results, done, ok = False, False, False
        for _ in range(max_steps):
            if done:
                break
            type_logits, tool_logits, click_logits = policy(tokens, images, torch.full((1,), float(has_results)), vision)
            legal = torch.tensor([tools, has_results, True], dtype=torch.bool)
            action_type = int(type_logits.masked_fill(~legal, float("-inf")).argmax())
            if action_type == 0 and tools:  # tool search
                if int(tool_logits.argmax()) == keyword:
                    has_results = True
            elif action_type == 1 and has_results:  # click
                done, ok = True, int(click_logits.argmax()) == target
            else:  # stop / invalid
                done = True
        success += int(ok)
        reached += int(has_results)
    return {"success": success / n, "reached": reached / n}


def main() -> None:
    torch.manual_seed(0)
    train = make_batch(512, 0)
    test = make_batch(128, 1)
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-3)
    for step in range(80):
        idx = torch.randint(0, 512, (64,))
        batch = {key: value[idx] for key, value in train.items()}
        loss = bc_loss(policy, batch, vision=True, tools=True)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == 79:
            print(f"step={step:02d} loss={loss.item():.3f}")
    print("full:", rollout(policy, test, vision=True, tools=True))
    print("no_vision:", rollout(policy, test, vision=False, tools=True))
    print("no_tools:", rollout(policy, test, vision=True, tools=False))


if __name__ == "__main__":
    main()
