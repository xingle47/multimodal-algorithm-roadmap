# 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`04`
- 阶段/性质：L · LLM 基础 / required
- 先修：03 · LLM 组件：Tokenizer、归一化、激活与解码
- 主论文：**RoFormer: Enhanced Transformer with Rotary Position Embedding**（2021）

## 1. 一句话目标

位置编码决定模型能否处理长度外推、图像二维位置和视频时间位置。后面 Qwen2-VL 的 M-RoPE、Qwen2.5-Omni 的 TMRoPE 都是 RoPE 的多轴扩展；不懂 RoPE 就只能背名词。

## 2. 这节的机制实验做什么

实现并比较 sinusoidal、learned、relative bias、RoPE、ALiBi、NoPE 六种位置编码；在一个小型 decoder-only 模型上训练长度 64、测试长度 128/256，记录 loss 和 attention 模式；手写 RoPE 的 rotate_half 与频率缩放并做单元测试。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `build_rope`：按位置 i/scale 与几何频率生成 (seq_len, head_dim) 的旋转 cos/sin。
- `rotate_half`：把最后一维前后两半互换并给前半取负，构成 RoPE 的 90 度旋转。
- `apply_rope`：对 q/k 施加旋转：x * cos + rotate_half(x) * sin。
- `rope_unit_tests`：检查旋转保范数、相对位置内积不变性与频率缩放。
- `SinusoidalPosition`：固定 sin/cos 表，任意长度可外推；乘一个小缩放与词嵌入量级匹配。
- `LearnedPosition`：训练长度内的可学习表；超出训练长度的位置填零，刻意展示外推失败。
- `CausalAttention`：在 Q/K 上做 RoPE，或在注意力 logits 上加 relative bias / ALiBi。
- `PosBlock`：LayerNorm + 因果注意力 + LayerNorm + ReLU FFN，均带残差。
- `PositionLM`：输入嵌入按需加绝对位置编码，注意力内部可做 RoPE/relative/ALiBi/NoPE。
- `total_params`：返回模型参数总量。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\02-llm-basics\04-llm-position-encoding\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 正弦位置编码为什么能让相对位移表示为线性变换？
2. 可学习绝对位置编码的长度外推问题是什么？
3. RoPE 为什么只旋转 Q/K，不旋转 V？旋转如何改变 attention 内积？
4. ALiBi 和 RoPE 在长度外推上的假设与做法有什么不同？
5. NoPE 为什么在部分 decoder-only 模型里仍然有效？
6. RoPE 的 base、频率、NTK 缩放、YaRN 和位置插值分别在改什么？
7. M-RoPE 的 (t,h,w) 三轴如何从一维 RoPE 扩展而来？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
