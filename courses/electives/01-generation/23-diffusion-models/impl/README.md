# 扩散模型基础：DDPM/DDIM、Score 与 Guidance · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`23`
- 阶段/性质：G · 生成模型（选修） / elective
- 先修：01 · 基础诊断（数学·PyTorch·评测）
- 主论文：**Denoising Diffusion Probabilistic Models**（2020）

## 1. 一句话目标

统一多模态模型里的图像生成、视频生成和离散扩散都建立在去噪/分数匹配上。不学 DDPM 的加噪过程、训练目标和采样器，读 Show-o/Janus/DiT 只能停留在结构图。

## 2. 这节的机制实验做什么

在同一套 2D toy 数据（双月/棋盘）上从零实现：线性 beta schedule、q_sample、epsilon-prediction loss、DDPM 采样、DDIM 采样和 classifier-free guidance；训练一个小 MLP，比较采样步数与样本质量（分布距离/可视化），并做至少两个消融。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `make_two_moons`：生成 n 个双月分布点，返回点和 0/1 标签。
- `sinusoidal_embedding`：把整数时间步映射为 dim 维向量。
- `EpsNet`：见代码中的行注释
- `linear_beta_schedule`：见代码中的行注释
- `q_sample`：见代码中的行注释
- `epsilon_cfg`：见代码中的行注释
- `ddpm_sample`：见代码中的行注释
- `ddim_sample`：见代码中的行注释
- `nearest_neighbor_metrics`：见代码中的行注释
- `total_params`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\01-generation\23-diffusion-models\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 前向加噪 q(x_t|x_0) 为什么可以闭式写成高斯？
2. DDPM 的训练目标是去噪 epsilon 还是直接预测 x_0？两者如何互相换算？
3. DDPM 的变分下界里每一项对应什么直觉？
4. DDIM 为什么可以少步数采样？它改变了边缘分布还是生成轨迹？
5. classifier-free guidance 的 w 如何影响多样性和条件一致性？
6. score matching、SDE 和潜空间扩散是什么关系？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
