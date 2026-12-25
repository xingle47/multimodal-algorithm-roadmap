# BLIP-2 最小实现：用 Q-Former 把图像压成少量 query

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现 BLIP-2 的核心接口：**可学习 query + 自注意力 + 图像交叉注意力**，输出固定数量的视觉摘要。

## 1. 一句话理解

BLIP-2 不想把整张图的所有 patch 都塞给大语言模型。它用 Q-Former 学 32 个 query token，让这些 query 去图像里找信息，再把它们交给冻结的 LLM。

本课把 query 数缩小为 4，深度缩小为 2 层，用一个分类头代替 LLM，先验证 Q-Former 的数据流。

## 2. 是什么

```text
图像 (B,3,32,32)
  → ImageEncoder                 (B,64,64)     # 64 个图像 token
  → 可学习 queries (1,4,64) → expand 成 (B,4,64)
  → QFormerBlock × 2:
      query 自注意力
      query→图像交叉注意力
      FFN + 残差
  → (B,4,64)
  → mean over queries          (B,64)
  → Linear                         (B,10)
```

## 3. 为什么这样设计

### 3.1 为什么用少量可学习 query

大语言模型接收 token 的成本与 token 数成正比。Q-Former 用固定的 `q` 个 query 汇总图像信息，把图像压缩到固定长度，便于和 LLM 对齐。

### 3.2 为什么 query 之间要自注意力

query 之间需要分工，有的关注物体、有的关注文字、有的关注布局。自注意力让不同 query 协调，避免重复提取同一块信息。

### 3.3 为什么 query 要交叉注意力到图像 token

自注意力只能在 query 之间交换信息，真正从图像获取内容需要 cross-attention：query 作为 Q，图像 token 作为 K/V。

### 3.4 为什么 BLIP-2 要冻结图像编码器和 LLM

如果三者一起更新，Q-Former 只负责桥接；BLIP-2 的目标是用一个轻量 Q-Former 去“读”已冻结的强大视觉编码器和 LLM。这样可以复用已有预训练权重，训练成本也更低。

> 本课为了在 CIFAR 小数据上从零训练，图像编码器和分类器也一起更新；这是学习架构的简化，不是完整的 BLIP-2 预训练配方。

## 4. 数据流与形状

| 位置 | 形状 |
|---|---|
| 图像 | `(B,3,32,32)` |
| ImageEncoder 输出 | `(B,64,64)`：64 个空间 token，每个 64 维 |
| Query tokens | `(B,4,64)` |
| Q-Former 输出 | `(B,4,64)` |
| 平均 query | `(B,64)` |
| 分类头输出 | `(B,10)` |

## 5. 核心函数：是什么 / 为什么 / 怎么做

### 5.1 `ImageEncoder`

- **是什么**：两层 stride-2 卷积 + 一层保持分辨率的卷积，输出 8×8 的 token 网格。
- **为什么**：Q-Former 需要一组可被查询的视觉 token。
- **怎么做**：`Conv → BN → ReLU` 堆叠；`flatten(2).transpose(1,2)` 得到 `(B,N,D)`。

### 5.2 `QFormerBlock`

- **是什么**：query 自注意力 + query 到图像交叉注意力 + FFN。
- **为什么**：在 query 内部协调，同时从图像读取信息。
- **怎么做**：三次残差更新；两个 `nn.MultiheadAttention`，第一次 Q=K=V=queries，第二次 Q=queries，K=V=image tokens。

### 5.3 `QFormer`

- **是什么**：可学习 query 表和若干 QFormerBlock。
- **为什么**：固定输出 token 数，作为视觉摘要接口。
- **怎么做**：`query_tokens` 是 `nn.Parameter`；`expand(B,-1,-1)` 后逐层更新，最后 LayerNorm。

### 5.4 `MiniBLIP2`

- **是什么**：图像编码器 + Q-Former + 分类头。
- **为什么**：用 CIFAR 分类验证 Q-Former 确实能提取可用视觉摘要。
- **怎么做**：对 query 输出做 mean pooling，再送入 Linear。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniBLIP2(d_model=64, n_heads=4, num_queries=4, num_layers=2)`，158,026 参数。
- 训练：AdamW，lr=2e-3，batch=64，15 epochs。
- 结果：`test_acc=0.4160`，`test_loss=1.8512`，耗时 18.61s。
- 完整输出：[results.md](results.md)。

## 7. 结果如何解释

- 41.60% 的准确率高于随机 10%，说明 query 确实能从图像 token 中抽出分类信息。
- 训练 loss 0.9020、测试 loss 1.8512，出现明显过拟合；2048 张图对 15.8 万参数模型来说偏少。
- Q-Former 的方法价值不在这个玩具分类准确率，而在于：**任意图像 → 固定少量视觉 token**，为接 LLM 提供了接口。
- 原论文会用预训练视觉编码器、预训练 LLM、更多数据和两阶段训练，效果完全不同。

## 8. 与原论文的差异

- 原论文 query 数是 32 个，本实现用 4 个；
- 原论文训练 Q-Former 时冻结视觉编码器和 LLM，本实现为了从零训练一起更新；
- 原论文 query 最终要送入 LLM，本实现用分类头代替；
- 没有图像-文本对比学习、图像-文本匹配、图像引导文本生成三任务联合训练。

本地官方代码：`courses/required/03-vision-multimodal/15-blip-2/code/LAVIS/`；官方项目：<https://github.com/salesforce/LAVIS/tree/main/projects/blip2>。

## 9. 自测问题

1. Q-Former 为什么能输出固定数量的视觉 token？
2. query 自注意力解决什么问题？只保留交叉注意力会怎样？
3. 图像 token 数量增加时，Q-Former 的计算量如何变化？
4. 为什么 BLIP-2 可以冻结视觉编码器和 LLM？
5. mean pooling 和取第一个 query 做分类有什么区别？
6. 如果接入 LLM，Q-Former 的输出应该接到 LLM 的什么位置？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\15-blip-2\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 BLIP](../../14-blip/README.md) · [下一课 LLaVA](../../../04-vlm-training/17-llava/README.md)。
