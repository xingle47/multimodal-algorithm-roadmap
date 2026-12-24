# 优化器、学习率与训练工程 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`05`
- 阶段/性质：L · LLM 基础 / required
- 先修：03 · LLM 组件：Tokenizer、归一化、激活与解码
- 主论文：**Decoupled Weight Decay Regularization**（2019）

## 1. 一句话目标

训练不收敛、loss 爆炸、显存 OOM 往往不是模型结构问题，而是优化器、学习率、初始化、精度和显存管理问题。算法岗需要能解释并复现这些选择。

## 2. 这节的机制实验做什么

从零实现 SGD-Momentum、Adam、AdamW、Adafactor 的核心更新（不调用现成 optimizer），在小 LM 上固定初始化、数据和步数对比 loss、显存和速度；再比较有无 warmup/cosine、梯度裁剪、权重衰减和 AMP。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `BaseOptimizer`：只保存参数列表与学习率，更新公式由子类实现。
- `SGDMomentum`：buf = momentum * buf + g；p = p - lr * buf。
- `Adam`：m/v 一阶二阶矩 + bias correction；weight_decay 以 g += wd*p 方式实现 L2。
- `AdamW`：与 Adam 相同的矩估计，但权重衰减直接乘在参数上（解耦）。
- `Adafactor`：二阶矩用行列均值分解（2D 参数）或完整向量（1D），并裁剪更新 RMS。
- `optimizer_state_bytes`：按算法估算 fp32 优化器状态张量的字节数（不含参数与梯度）。
- `CausalLM`：词嵌入 + 位置嵌入 + Pre-LN TransformerEncoder + 共享 lm_head。
- `total_params`：返回模型参数总量。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\02-llm-basics\05-llm-training-optimizers\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. SGD+Momentum、RMSProp、Adam、AdamW 的更新公式分别是什么？
2. Adam 的 bias correction 解决什么问题？
3. L2 正则和 weight decay 在 Adam 中为什么等价/不等价？
4. Adafactor、Adam-8bit、Lion、Sophia 分别在省什么、牺牲什么？
5. 学习率 warmup + cosine/linear decay 的动机是什么？
6. 混合精度为什么会丢失精度？grad scaler 在保护什么？
7. 梯度检查点、梯度累积和 ZeRO 各解决什么显存问题？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
