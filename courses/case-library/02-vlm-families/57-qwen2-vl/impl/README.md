# Qwen2-VL 最小实现：M-RoPE 三轴旋转位置编码

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现 Qwen2-VL 的 **M-RoPE**：把头维度拆成时间、高度、宽度三段，每一段用自己的位置坐标做旋转位置编码。

## 1. 一句话理解

普通 RoPE 只用一个位置标量。Qwen2-VL 的 M-RoPE 用 `(t, h, w)` 三个坐标，把时间、行、列分别编码进注意力的不同维度段。这样图像 patch 保留二维空间，视频还能包含时间轴。

## 2. 数据流

```text
图像 (B,3,32,32)
  → PatchEmbed(8x8)               (B,16,128)
  → positions: (t=0, h=row, w=col) (B,16,3)
  → MRoPEBlock × 2
      QKV 投影
      Q/K 按 sections=(16,24,24) 分别旋转
      多头注意力
      FFN
  → mean pooling                   (B,128)
  → Linear(128,10)
```

## 3. M-RoPE 是什么

标准 RoPE 对每个位置 `p` 生成角度 `p × ω`，然后把 Q/K 的成对维度旋转。M-RoPE 把 head 维度切成三段：

- 第一段用时间坐标 `t`；
- 第二段用行坐标 `h`；
- 第三段用列坐标 `w`。

本实现中 `head_dim=64`，`sections=(16,24,24)`，三段长度之和正好 64。图像 token 的时间坐标保持 0，行/列随 4×4 patch 网格变化。

## 4. 核心函数：是什么 / 为什么 / 怎么做

### 4.1 `MRoPE._apply_rotary`

- **是什么**：对每个 section 用自己的位置生成 cos/sin 并旋转。
- **为什么**：不同模态维度需要不同的位置语义。
- **怎么做**：`q` 是对 `(t,h,w)`，`k` 也是；每段内部用标准的 `x*cos + rotate_half(x)*sin`。

### 4.2 `MRoPEAttention`

- **是什么**：带 M-RoPE 的多头注意力。
- **为什么**：让注意力分数依赖二维/三维位置。
- **怎么做**：`qkv` 一次线性投影，reshape 成多头，Q/K 旋转后做点积。

### 4.3 `MiniQwen2VL`

- **是什么**：patch embedding + 2 层 MRoPEBlock + 分类头。
- **为什么**：在 CIFAR 上验证位置编码和注意力的整体数据流。
- **怎么做**：图像 patch → 4×4 token → 三轴位置 → 两个 block → mean pooling。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniQwen2VL(d_model=128, n_heads=2, n_layers=2)`，291,210 参数。
- 训练：AdamW，lr=2e-3，batch=64，15 epochs。
- 结果：最终 `test_acc=0.3418`，`test_loss=1.9527`，耗时 19.29s；最高单轮 test accuracy 是 epoch 14 的 0.3809。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 34.18% 高于随机 10%，说明 M-RoPE 注意力的数据流成立。
- 由于从头训练、只有 16 个视觉 token、没有 CLS、没有文本 token，结果不高。
- Qwen2-VL 的核心优势还包含动态分辨率、视觉 token 压缩和大规模预训练，不能只归因于 M-RoPE。

## 7. 一个真实调试点

最初把旋转函数命名为 `_apply`，结果和 `nn.Module._apply` 冲突，调用 `model.to(device)` 时报 `MRoPE._apply() missing 1 required positional argument: 'positions'`。改名为 `_apply_rotary` 后恢复。这提醒我们：自定义 `nn.Module` 子类不要覆盖 PyTorch 内部方法名。

## 8. 与官方实现的差异

- 官方 Qwen2-VL 在 LLM 的注意力里使用 M-RoPE，并有文本/图像/视频 token 的统一位置；
- 本实现只对图像 patch 做 t/h/w 位置，文本用固定 prompt 还没有实现；
- 官方用大规模 LLM 和动态分辨率；本实验用小模型完成分类。

本地官方代码：`courses/case-library/02-vlm-families/57-qwen2-vl/code/Qwen2-VL/`；项目：<https://github.com/QwenLM/Qwen2-VL>。

## 9. 自测问题

1. 普通 RoPE 和 M-RoPE 的最大区别是什么？
2. 为什么图像 token 的时间坐标为 0？
3. `sections=(16,24,24)` 表示什么？
4. 旋转 Q/K 为什么不会改变注意力内积的模长？
5. 如果要处理视频，M-RoPE 的 t 坐标应如何设置？
6. 为什么文本 token 也要一起参与 M-RoPE？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\57-qwen2-vl\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Qwen-VL](../../56-qwen-vl/README.md) · [下一课 Qwen2.5-VL](../../58-qwen2.5-vl/README.md)。
