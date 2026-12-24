# LLaVA-1.5 最小实现：MLP projector

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课只改一个核心变量：把 LLaVA 的线性 projector 换成 **两层 MLP + GELU**，其余实验条件与 08 课一致。

## 1. 一句话理解

LLaVA-1.5 的关键改进之一是用 MLP projector 代替线性 projector，再配合更多学术 VQA 数据、正确 prompt 格式和更高输入分辨率，让简单基线变强。

## 2. 与 08 课 LLaVA 的差别

| 项目 | LLaVA | LLaVA-1.5 |
|---|---|---|
| projector | 线性层 | 2 层 MLP + GELU |
| 训练数据 | 原始视觉指令数据 | 加入学术 VQA 数据 |
| prompt | 原始格式 | 统一、更稳定的对话模板 |
| 输入分辨率 | 较低 | 提升到更高分辨率 |
| 思路 | 证明简单结构可行 | 用最小改动把基线做强 |

本课只把 **projector** 改成 MLP，其他条件不变，以便观察这一项变化的影响。

## 3. 为什么用 MLP projector

- 线性层只能做一次线性变换；
- MLP 可以学习“视觉特征到语言特征”的非线性映射；
- 但参数更多，小数据上更容易过拟合。

## 4. 数据流与形状

```text
(B,3,32,32)
  → ImageEncoder             (B,128)
  → MLPProjector(128→256→64)  (B,64)
  → output_embeddings.T       (10,64)
  → logits                    (B,10)
```

## 5. 核心函数

### 5.1 `ImageEncoder`

与 08 课相同：三层卷积 + 批归一化 + ReLU + 全局平均池化。

### 5.2 `MLPProjector`

- `Linear(128,256)`
- `GELU()`
- `Linear(256,64)`

这是 LLaVA-1.5 投影器的玩具版本；真实模型使用更大的维度。

### 5.3 `MiniLLaVA15.forward`

图像特征 → MLP projector → 与 10 个输出类 token 点积 → logits。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test（与 08 课完全一致）。
- 模型：`MiniLLaVA15(feature_dim=128, hidden_dim=256, llm_dim=64)`，143,808 参数。
- 优化：AdamW，lr=2e-3，batch=64，15 epochs。
- 结果：最终 `test_acc=0.4219`，`test_loss=2.2554`；最高单轮 test accuracy 是 epoch 12 的 0.4336。
- 耗时：16.59s。
- 完整输出：[results.md](results.md)。

## 7. 与 08 课对比

| 模型 | projector | 参数量 | 最终 test_acc |
|---|---|---:|---:|
| LLaVA（08） | Linear 128→64 | 102,592 | 0.4414 |
| LLaVA-1.5（09） | MLP 128→256→64 | 143,808 | 0.4219 |

在只有 2048 张训练图、15 个 epoch 的玩具设置下，MLP 没有超过线性 projector，且两者都严重过拟合（训练 loss 降到 0.5 左右、测试 loss 超过 2.2）。

这说明：

1. **结构更强不等于小数据一定更好**；
2. LLaVA-1.5 的提升来自 projector + 数据 + prompt + 分辨率等一整套改动，不是单独换 MLP 就能复现；
3. 在 5090 的小实验里，应该先用同一数据、同一训练预算做消融，而不是只看模型结构。

## 8. 与原论文的差异

- 原论文的 MLP 维度远大于本实验；
- 原论文使用大规模视觉指令/学术 VQA 数据、预训练 CLIP 视觉编码器和 LLM；
- 本实现用 10 个输出 token embedding 代替 LLM；
- 我们关闭了其他变化，只保留 projector 这一项差异。

官方代码：<https://github.com/haotian-liu/LLaVA>；本地官方代码：`courses/required/04-vlm-training/16-llava-1.5/code/LLaVA/`。

## 9. 自测问题

1. LLaVA-1.5 相比 LLaVA 改了哪几个地方？
2. 为什么 MLP projector 的参数量更大？
3. 为什么本实验中 MLP 没有提升？
4. 如果要验证 MLP 的收益，应该怎样控制数据和训练预算？
5. 真实 LLaVA-1.5 中，学术 VQA 数据具体起了什么作用？
6. MLP 和 Q-Former 两种连接器的差异是什么？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\16-llava-1.5\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 LLaVA](../../15-llava/README.md) · [下一课 VLM 入门综述](../../../../case-library/02-vlm-families/44-vlm-survey/README.md)。
