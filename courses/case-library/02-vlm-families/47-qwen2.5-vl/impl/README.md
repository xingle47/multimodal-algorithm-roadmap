# Qwen2.5-VL 最小实现：窗口注意力视觉编码器

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现 Qwen2.5-VL 视觉侧的关键思想：**窗口注意力**。大部分层只在局部窗口内算注意力，再用一个全局 block 让窗口之间交换信息。

## 1. 一句话理解

高分辨率图像会产生大量视觉 token。全图注意力的复杂度是 `O(N²)`，Qwen2.5-VL 用窗口注意力把复杂度降为约 `O(N·w²)`，并通过全局层保持整图理解。

## 2. 数据流

```text
图像 (B,3,32,32)
  → PatchEmbed(4x4)            (B,64,64)   # 8x8 网格
  → 可学习位置编码
  → WindowBlock × 2
      4x4 窗口切分 → 窗口内自注意力 → 还原
  → GlobalBlock
      全部 64 个 token 做一次全局注意力
  → mean pooling                (B,64)
  → Linear(64,10)
```

在这个设置里，8×8 网格被切成 2×2 个窗口，每个窗口有 4×4=16 个 token。

## 3. 为什么用窗口注意力

### 3.1 复杂度

如果视觉 token 数是 `N`，窗口大小是 `w²` 个 token：

- 全图注意力：`O(N²)`；
- 窗口注意力：`O(N·w²)`。

当图像分辨率提高时，`N` 增长很快。窗口注意力把每个 token 的比较范围限制在局部，显著降低计算和显存。

### 3.2 为什么还需要全局层

如果所有层都只有窗口注意力，窗口之间永远不交流。本课在最后一层加入 `GlobalBlock`，让全局信息汇总；真实 Qwen2.5-VL 会按设计混合局部窗口注意力和全局注意力。

### 3.3 和 Swin 的区别

Swin 使用移位窗口 + PatchMerging 形成层级；本课为了聚焦 Qwen2.5-VL 的窗口注意力，省略了移位和层级合并，只保留窗口切分和一次全局交互。

## 4. 核心函数：是什么 / 为什么 / 怎么做

### 4.1 `WindowAttention`

- **是什么**：对每个局部窗口独立做 `nn.MultiheadAttention`。
- **为什么**：避免全图 token 两两比较。
- **怎么做**：将 `(B,H,W,C)` reshape 成 `(B*nW,w*w,C)`，批量做注意力，再还原。

### 4.2 `WindowBlock`

- **是什么**：窗口注意力 + FFN 的残差块。
- **为什么**：让局部特征充分变换。
- **怎么做**：LayerNorm 后窗口注意力，再加 LayerNorm 和 MLP。

### 4.3 `GlobalBlock`

- **是什么**：对全部 64 个 token 做一次全图自注意力。
- **为什么**：让不同窗口的信息通信。
- **怎么做**：`view(B,N,C)` 后使用 `nn.MultiheadAttention`。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniQwen2_5VL(d_model=64, n_heads=4, n_window_layers=2, window_size=4)`，108,426 参数。
- 训练：AdamW，lr=2e-3，batch=64，15 epochs。
- 结果：`test_acc=0.4199`，`test_loss=1.8447`，耗时 17.80s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 41.99% 高于随机 10%，说明窗口注意力 + 最后全局层能完成分类。
- 该结果高于 12 课 M-RoPE 的 34.18%，说明在本小图上窗口切分配合全局层提供了更合适的归纳偏置。
- 这不是 Qwen2.5-VL 的真实规模；真实模型使用 ViT、native dynamic resolution、动态 FPS 采样、M-RoPE 和大规模 LLM。

## 7. 与官方实现的差异

- 官方视觉编码器使用更深的 ViT、更高分辨率、窗口注意力和全局注意力的特定组合；
- 本课使用 8×8 小网格、2 个窗口层、1 个全局层；
- 没有实现 M-RoPE、native resolution、视频动态 FPS 等完整机制；
- 用分类头代替 LLM。

本地官方代码：`courses/case-library/02-vlm-families/47-qwen2.5-vl/code/Qwen2.5-VL/`；项目：<https://github.com/QwenLM/Qwen2.5-VL>。

## 8. 自测问题

1. 窗口注意力复杂度为什么从 `O(N²)` 降到 `O(Nw²)`？
2. 为什么需要全局层？
3. 窗口大小越大，计算量与精度如何权衡？
4. 如果输入分辨率翻倍，窗口数量怎样变化？
5. Qwen2.5-VL 的窗口注意力与 Swin 的 shifted window 有何区别？
6. 只保留窗口层、不做全局层，模型会失去什么能力？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\47-qwen2.5-vl\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Qwen2-VL](../../46-qwen2-vl/README.md) · [下一课 Qwen3-VL](../../48-qwen3-vl/README.md)。
