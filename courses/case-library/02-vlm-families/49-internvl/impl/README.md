# InternVL 最小实现：视觉编码器缩放与 QLLaMA 式对齐

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现 InternVL 的两个主题：**把视觉编码器宽度放大**，以及**用可学习 query 做视觉-语言对齐**。实验比较 width=16 和 width=32 两个视觉编码器。

## 1. 一句话理解

InternVL 的代表性思路是：把视觉基础模型做大，再与语言模型对齐。本课用小 CNN 表示视觉编码器、用可学习 query 的交叉注意力表示 QLLaMA 式连接器，然后比较不同视觉宽度。

## 2. 数据流

```text
图像 (B,3,32,32)
  → InternVisionEncoder(width)
      3 层卷积，输出 (B,64,4*width)
  → QLLaMAAligner
      可学习 queries (B,8,4*width)
      query 自注意力
      query → 图像 token 交叉注意力
      FFN
  → mean over queries              (B,4*width)
  → LayerNorm → Linear(4*width,10)
```

width=16 时视觉通道是 64；width=32 时视觉通道是 128。

## 3. 为什么这样设计

### 3.1 为什么要放大视觉编码器

视觉基础模型越大，通常能获得越强的表征能力。但代价是参数量和计算量上升，同时需要更多数据才能发挥优势。

### 3.2 为什么需要对齐器

视觉编码器输出的是图像空间的特征，语言模型接收的是语言空间的 token。QLLaMA 式连接器用可学习 query 从视觉 token 中抽取信息，再交给语言模型。

### 3.3 为什么实验中更宽的模型反而更差

本实验只有 2048 张图、12 个 epoch，更大的 width 参数量从 75k 增加到 295k，更容易记住训练集。InternVL 的缩放收益依赖大规模预训练数据，而不是在小数据上从零训练。

## 4. 核心函数

### 4.1 `InternVisionEncoder`

- **是什么**：宽度可配置的三层 CNN。
- **为什么**：用 width 模拟 InternVL 的视觉基础模型缩放。
- **怎么做**：通道数按 `width -> 2*width -> 4*width` 变化，输出 64 个 token。

### 4.2 `QLLaMAAligner`

- **是什么**：可学习 query + 自注意力 + 交叉注意力。
- **为什么**：将图像 token 对齐到语言模型可用的固定数量 token。
- **怎么做**：query 先相互自注意力，再对图像 token 做交叉注意力，最后 FFN。

### 4.3 `MiniInternVL`

- 图像编码器 → 对齐器 → 平均 query → 分类头。
- 实验固定 query=8、学习率和其他超参数，只改变 width。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 配置：
  - width=16：75,210 参数，12 epochs；
  - width=32：294,794 参数，12 epochs。
- 结果：width=16 `test_acc=0.3828`；width=32 `test_acc=0.3672`。
- 完整输出：[results.md](results.md)。

## 6. 如何解释结果

- 更宽的模型参数约是 4 倍，但测试准确率没有提升，反而略低；
- 这说明“放大模型”不能替代数据和预训练；
- InternVL 论文中的 6B 视觉编码器是在大规模视觉数据上训练的，和本课 2048 张 CIFAR 图完全不同；
- QLLaMA 对齐器和分类头能运行，说明视觉 token → query token 的对齐接口成立。

> 计时提示：同一进程内第一次训练会承担 CUDA/内核初始化开销，因此 width=16 的 17.19s 和 width=32 的 1.79s 不适合直接比较速度；这里重要的是准确率与参数量。

## 7. 与官方实现的差异

- 官方 InternVL 使用 6B 视觉编码器和 LLM；
- 本实验只用小 CNN 和一个查询对齐器；
- 官方有大规模多任务数据和对齐训练；本实验用 CIFAR 分类验证接口；
- 官方还包括高分辨率处理和多阶段训练，本实验未实现。

本地官方代码：`courses/case-library/02-vlm-families/49-internvl/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 8. 自测问题

1. 为什么视觉编码器放大后需要更多数据？
2. QLLaMA 对齐器的作用是什么？
3. 可学习 query 的数量如何影响性能与计算量？
4. 为什么 width=32 在 CIFAR 子集上没有超过 width=16？
5. InternVL 的 6B 视觉编码器和小 CNN 在训练数据需求上有什么差别？
6. 对齐器和 projector 的区别是什么？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\49-internvl\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Qwen3-VL](../../48-qwen3-vl/README.md) · [下一课 InternVL 1.5](../../50-internvl-1.5/README.md)。
