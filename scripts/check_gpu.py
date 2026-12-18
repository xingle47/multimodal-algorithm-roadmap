"""Minimal RTX 5090 / Blackwell GPU sanity check.

Run from the activated Python environment:
    python scripts/check_gpu.py
"""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        print("ERROR: cannot import torch:", exc)
        print("Install a PyTorch build from https://pytorch.org/get-started/locally/")
        return 1

    print(f"torch: {torch.__version__}")
    print(f"torch CUDA: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. Check the wheel/CUDA build and WSL GPU access.")
        return 1

    count = torch.cuda.device_count()
    print(f"device count: {count}")
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        memory_gb = props.total_memory / (1024**3)
        capability = torch.cuda.get_device_capability(index)
        print(
            f"gpu[{index}]: {props.name}, capability={capability}, "
            f"memory={memory_gb:.1f} GiB"
        )

    capability = torch.cuda.get_device_capability(0)
    if capability != (12, 0):
        print("WARNING: expected RTX 5090/Blackwell capability (12, 0).")

    try:
        x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        y = x @ x
        torch.cuda.synchronize()
        print(f"bf16 matmul: OK (sample={y[0, 0].item():.4f})")
    except Exception as exc:
        print("ERROR: bf16 matmul failed:", exc)
        return 1

    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
