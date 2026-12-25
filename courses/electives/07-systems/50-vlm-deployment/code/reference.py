"""Readable PyTorch reference for PagedAttention-style KV cache management.

This is the teaching reference for the VLM deployment course. It mirrors the
mechanism experiments in impl/core.py with a smaller surface: a block-table
backed KV store and one attention function. It does not use vLLM, pretrained
weights, or the network. Run this file directly for a tiny self-check.
"""

import torch


class PagedKVCache:
    """KV cache whose logical token positions map to non-contiguous physical blocks."""

    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, block_size: int = 16, num_blocks: int = 128) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.total_slots = block_size * num_blocks
        self.storage = torch.zeros(num_layers, 2, self.total_slots, num_kv_heads, head_dim)
        self.block_tables: dict[int, list[int]] = {}
        self.free_blocks = list(range(num_blocks))
        self.lengths: dict[int, int] = {}

    def allocate(self, seq_id: int, num_tokens: int) -> None:
        """Reserve the initial blocks for a new sequence."""
        need = (num_tokens + self.block_size - 1) // self.block_size
        if need > len(self.free_blocks):
            raise RuntimeError("not enough free KV blocks")
        self.block_tables[seq_id] = [self.free_blocks.pop(0) for _ in range(need)]
        self.lengths[seq_id] = 0

    def _slots(self, seq_id: int, start: int, count: int) -> torch.Tensor:
        """Map logical positions [start, start + count) to physical slots."""
        positions = torch.arange(start, start + count, dtype=torch.long)
        table = torch.tensor(self.block_tables[seq_id], dtype=torch.long)
        block_ids = table[positions // self.block_size]
        offsets = positions % self.block_size
        return block_ids * self.block_size + offsets

    def write(self, seq_id: int, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Append keys/values of shape (num_layers, count, num_kv_heads, head_dim)."""
        start = self.lengths[seq_id]
        count = keys.shape[1]
        total = start + count
        needed = (total + self.block_size - 1) // self.block_size
        while len(self.block_tables[seq_id]) < needed:
            if not self.free_blocks:
                raise RuntimeError("not enough free KV blocks")
            self.block_tables[seq_id].append(self.free_blocks.pop(0))
        slots = self._slots(seq_id, start, count)
        for layer in range(self.num_layers):
            self.storage[layer, 0, slots] = keys[layer]
            self.storage[layer, 1, slots] = values[layer]
        self.lengths[seq_id] = total

    def read(self, seq_id: int, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather the sequence's K/V for one layer in logical order."""
        count = self.lengths[seq_id]
        slots = self._slots(seq_id, 0, count)
        return self.storage[layer, 0, slots], self.storage[layer, 1, slots]

    def release(self, seq_id: int) -> None:
        """Return all physical blocks of a finished sequence to the pool."""
        for block in self.block_tables.pop(seq_id, []):
            self.free_blocks.append(block)
        self.lengths.pop(seq_id, None)
        self.free_blocks.sort()


def paged_attention(cache: PagedKVCache, seq_id: int, layer: int, query: torch.Tensor) -> torch.Tensor:
    """Attention over a paged KV cache. query has shape (num_kv_heads, n_q, head_dim)."""
    key, value = cache.read(seq_id, layer)
    key = key.transpose(0, 1)
    value = value.transpose(0, 1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / (cache.head_dim ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, value)


def main() -> None:
    """Check that paged reads equal a dense reference for a non-contiguous block table."""
    torch.manual_seed(0)
    cache = PagedKVCache(num_layers=1, num_kv_heads=2, head_dim=4, block_size=4, num_blocks=16)
    cache.allocate(seq_id=0, num_tokens=6)
    cache.allocate(seq_id=1, num_tokens=4)
    keys = torch.randn(1, 11, 2, 4)
    values = torch.randn_like(keys)
    cache.write(0, keys[:, :6], values[:, :6])
    cache.write(1, torch.randn(1, 4, 2, 4), torch.randn(1, 4, 2, 4))
    cache.write(0, keys[:, 6:], values[:, 6:])
    query = torch.randn(2, 1, 4)
    out = paged_attention(cache, 0, 0, query)
    dense_k = keys[0].transpose(0, 1)
    dense_v = values[0].transpose(0, 1)
    dense_scores = torch.matmul(query, dense_k.transpose(-2, -1)) / (cache.head_dim ** 0.5)
    reference = torch.matmul(torch.softmax(dense_scores, dim=-1), dense_v)
    diff = (out - reference).abs().max().item()
    print("block_table_seq0:", cache.block_tables[0])
    print("max_abs_diff:", f"{diff:.3e}")
    assert diff < 1e-6


if __name__ == "__main__":
    main()
