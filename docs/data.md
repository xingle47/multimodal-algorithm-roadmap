# 本地数据集与准备脚本

实验数据放在仓库根目录的 `data/`，整个目录不提交到 Git；准备逻辑在 [scripts/prepare_datasets.py](../scripts/prepare_datasets.py)。

## 数据集

| 名称 | 用途 | 来源 | 本地文件 | 规模 |
|---|---|---|---|---|
| Tiny Shakespeare | 01 Transformer 字符级语言模型 | [karpathy/char-rnn](https://github.com/karpathy/char-rnn) 的 `input.txt`；内容为公版莎士比亚 | `data/tinyshakespeare.txt` | 1,115,394 字节 |
| CIFAR-10 子集 | 02-41 的视觉/多模态小实验 | [uoft-cs/cifar10](https://huggingface.co/datasets/uoft-cs/cifar10)，HF mirror | `data/cifar10_tiny.pt` | 2048 train / 512 test，3×32×32 |

## 一键准备

```bash
.venv\Scripts\python scripts\prepare_datasets.py
```

脚本会：

1. 如果缺 Tiny Shakespeare，就从 jsDelivr 镜像下载；
2. 从 Hugging Face mirror 加载 CIFAR-10，按固定随机种子打乱，保存 2048 张训练和 512 张测试图；
3. 保存为单个 `.pt` 文件：`train_images`、`train_labels`、`test_images`、`test_labels`、`classes`。

## 为什么用小子集

- 每课只做可行性验证、原理展示和结果对照，不追求 SOTA；
- 5090 上每个实验几秒到几十秒，适合反复改代码；
- 小数据能明显暴露“从零训练”和“预训练/迁移”的差异（例如 ViT 在 CIFAR 子集上弱于 ResNet）。

## CIFAR-10 的类别

```text
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
```

## 网络

- 默认使用 `https://hf-mirror.com` 作为 `HF_ENDPOINT`。
- `HF_DATASETS_CACHE` 默认在仓库的 `.cache/datasets`，避免写系统盘用户目录。
- network 不通时可以提前下载数据；所有实验脚本都会检查本地数据是否存在，并给出准备命令。

## 许可与引用

- Tiny Shakespeare：公版文本集合，从 Karpathy char-rnn 仓库获取。
- CIFAR-10：由多伦多大学发布，学术/研究用途请遵守原始数据集页面说明；Hugging Face 页面是镜像分发。
- 本仓库只保存小子集用于课程实验，不承诺任何模型性能排名。
