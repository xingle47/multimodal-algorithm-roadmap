# Prismatic VLMs 最小实现：固定语言骨干下的 projector / token 预算消融

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Prismatic VLMs 是一篇设计空间研究。本课不追逐新结构，而是固定语言骨干，只改变 projector 类型和视觉 token 数，在同一个 CIFAR 小样本预算下做消融。

## 1. 一句话理解

控制变量：保持图像输入、训练数据、优化器和语言 Transformer 不变，只改两个设计维度：

1. projector：`Linear` 还是 `MLP`；
2. visual token 数：4、16 还是 64。

## 2. 数据流

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4, d_vision=128)      (B,64,128)
  → TokenCompressor(target K)          (B,K,128)
  → Projector (linear / MLP)           (B,K,64)
prompt → char embedding                (B,L,64)
  → [CLS] + visual + prompt
  → 固定语言骨干 TransformerEncoderLayer × 2
  → [CLS] → Linear(64,10)
```

视觉 token 压缩方式：对 8×8 特征图做 `adaptive_avg_pool2d` 到 `sqrt(K)×sqrt(K)`；K=64 时直接保留全部 token。

## 3. 为什么做这种消融

- 只看一个模型的最终准确率，不知道收益来自 projector、token 数还是语言模型；
- Prismatic 的控制变量方法强迫我们每次只改变一个因子；
- 本课固定语言骨干，保持训练预算一致，比较 2×3=6 种配置。

## 4. 核心函数

### 4.1 `TokenCompressor`

- K=4：8×8 → 2×2；
- K=16：8×8 → 4×4；
- K=64：不压缩。

### 4.2 `LinearProjector` / `MLPProjector`

- 线性：`Linear(128,64)`；
- MLP：`Linear(128,64) → GELU → Linear(64,64)`。

### 4.3 `MiniVLM`

PatchEmbed → token 压缩 → projector → `[CLS] + visual + prompt` → 2 层 Transformer → CLS 分类。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- prompt：`what is in this image?`，字符级。
- 训练：每个配置 5 epochs，batch=64，AdamW lr=2e-3。
- 完整结果：[results.md](results.md)。

| projector | visual tokens | 参数 | test_acc |
|---|---:|---:|---:|
| linear | 4 | 89,354 | 0.3125 |
| linear | 16 | 89,354 | 0.3223 |
| linear | 64 | 89,354 | 0.3418 |
| mlp | 4 | 93,514 | 0.2441 |
| mlp | 16 | 93,514 | 0.2930 |
| mlp | 64 | 93,514 | 0.3125 |

## 6. 如何解释结果

- 在固定语言骨干下，visual token 从 4 增加到 64，两种 projector 的准确率都上升，说明本任务中保留更多视觉信息更重要。
- 在本小数据、5 epoch 预算下，linear projector 在所有 token 数下都优于 MLP；MLP 多出的参数没有带来收益，反而可能更难优化/更易过拟合。
- 这只是一组固定预算消融，不能证明“linear 永远更好”；真实 Prismatic 结论依赖更大规模训练和完整数据配方。
- 参数量差异很小（约 4k），但结果仍体现 projector 和 token 数的交互。

## 7. 与官方实现的差异

- 官方 Prismatic 系统比较视觉 backbone、图像分辨率、projector、LLM 和数据配方；
- 本课只固定 d_vision=128、d_model=64 和 2 层语言骨干，改变 projector 与 token 数；
- 没有使用真正的 LLM，也不是完整 VLM 生成；
- 训练预算极小，结果用于教学和实验方法，不用于论文结论复现。

本地官方代码：`courses/required/04-vlm-training/17-prismatic-vlms/code/prismatic-vlms/`；项目：<https://github.com/TRI-ML/prismatic-vlms>。

## 8. 自测问题

1. 为什么控制变量对 VLM 设计空间研究重要？
2. token 数增加时，语言骨干的计算成本如何变化？
3. 线性 projector 为什么可能优于 MLP？
4. 如果只允许改一个变量，你会优先改什么？
5. Prismatic 如何定义公平的评测协议？
6. 视觉分辨率、视觉 token 数和 LLM 大小之间如何权衡？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\17-prismatic-vlms\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 InstructBLIP](../../../../case-library/03-methods/62-instructblip/README.md) · [下一课 What Matters When Building VLMs](../../18-what-matters-vlm/README.md)。
