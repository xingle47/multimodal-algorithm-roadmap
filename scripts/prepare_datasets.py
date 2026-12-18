"""Download and materialize the small datasets used by the labs.

The experiments intentionally use a *small* local subset:
- Tiny Shakespeare (character-level language modeling)
- CIFAR-10 (2048 train + 512 test images) via a Hugging Face dataset mirror

Run from the repository root with:
    .venv\\Scripts\\python scripts\\prepare_datasets.py
"""

from __future__ import annotations

import os
from pathlib import Path
import urllib.request

# Use the mirror by default on this machine; callers can override the variable.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_DATASETS_CACHE", str(Path(__file__).resolve().parents[1] / ".cache" / "datasets"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TINY_SHAKESPEARE = DATA / "tinyshakespeare.txt"
CIFAR_TINY = DATA / "cifar10_tiny.pt"
CIFAR_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def download_text_if_needed() -> None:
    """Fetch the public-domain Tiny Shakespeare corpus if it is absent."""
    if TINY_SHAKESPEARE.exists() and TINY_SHAKESPEARE.stat().st_size > 100_000:
        return

    DATA.mkdir(parents=True, exist_ok=True)
    url = "https://cdn.jsdelivr.net/gh/karpathy/char-rnn@master/data/tinyshakespeare/input.txt"
    print(f"download {url}")
    with urllib.request.urlopen(url, timeout=120) as response:
        content = response.read()
    TINY_SHAKESPEARE.write_bytes(content)
    print(f"saved {TINY_SHAKESPEARE} ({len(content):,} bytes)")


def image_to_tensor(image) -> torch.Tensor:
    """Convert one PIL image from the HF dataset to uint8 CHW."""
    array = np.array(image.convert("RGB"), dtype=np.uint8)
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    return tensor


def prepare_cifar10() -> None:
    """Load a small, shuffled CIFAR-10 subset from the HF mirror and save it."""
    if CIFAR_TINY.exists() and CIFAR_TINY.stat().st_size > 1_000_000:
        print(f"already exists: {CIFAR_TINY}")
        return

    train = load_dataset("uoft-cs/cifar10", split="train").shuffle(seed=42).select(range(2048))
    test = load_dataset("uoft-cs/cifar10", split="test").shuffle(seed=42).select(range(512))

    def convert(split):
        images = torch.stack([image_to_tensor(item["img"]) for item in split])
        labels = torch.tensor(split["label"], dtype=torch.long)
        return images, labels

    train_images, train_labels = convert(train)
    test_images, test_labels = convert(test)
    payload = {
        "train_images": train_images,
        "train_labels": train_labels,
        "test_images": test_images,
        "test_labels": test_labels,
        "classes": CIFAR_CLASSES,
        "source": "uoft-cs/cifar10 via Hugging Face mirror",
        "seed": 42,
    }
    torch.save(payload, CIFAR_TINY)
    print(f"saved {CIFAR_TINY}")
    print(f"train={tuple(train_images.shape)} test={tuple(test_images.shape)}")


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    download_text_if_needed()
    prepare_cifar10()


if __name__ == "__main__":
    main()
