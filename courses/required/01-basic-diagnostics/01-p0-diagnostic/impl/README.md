# 基础诊断（数学·PyTorch·评测） · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`01`
- 阶段/性质：P0 · 基础诊断 / required
- 先修：无
- 主论文：**The Matrix Calculus You Need For Deep Learning**（2018）

## 1. 一句话目标

开始读 Transformer 之前，先确认线性代数、概率、微分、反向传播、训练循环和评测统计没有硬缺口。诊断的价值不是再上一门数学课，而是找到“哪一块不会”并补齐。

## 2. 这节的机制实验做什么

运行 impl/diagnostic.py：先做 20 道可自动评分的选择题，再在 impl/self_check.py 手写 softmax、交叉熵、一个线性层反向传播、一个训练循环和 bootstrap 置信区间（脚本自动测试）。任一模块低于 80% 的，按 docs/foundations.md 的补课清单逐个补齐；不要凭“大概会”跳过。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `get_device`：见代码中的行注释
- `set_seed`：见代码中的行注释
- `softmax`：见代码中的行注释
- `cross_entropy`：见代码中的行注释
- `softmax_ce_grad`：见代码中的行注释
- `linear_forward_backward`：见代码中的行注释
- `make_toy_data`：见代码中的行注释
- `fit_logistic`：见代码中的行注释
- `evaluate_logistic`：见代码中的行注释
- `bootstrap_ci`：见代码中的行注释
- `bootstrap_coverage`：见代码中的行注释
- `bf16_weight_gb`：见代码中的行注释
- `kv_cache_bytes`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\01-basic-diagnostics\01-p0-diagnostic\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. softmax 加交叉熵的梯度为什么是 (p - y)/batch？
2. 交叉熵、KL 和负对数似然分别衡量什么？
3. 矩阵乘法、广播、reshape 和 transpose 在 attention 中分别出现在哪一步？
4. autograd 如何构造反向图？detach、no_grad 和 retain_graph 各自什么时候使用？
5. Adam 的一阶/二阶动量在优化什么？weight decay 和 L2 penalty 有什么区别？
6. 训练/验证/测试为什么要分开？置信区间和“随机种子波动”应如何报告？
7. 一个 7B 模型 BF16 权重需要多少显存？KV cache 随序列长度怎样增长？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
