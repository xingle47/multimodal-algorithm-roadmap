# Flow Matching、Rectified Flow 与 DiT · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`25`
- 阶段/性质：G · 生成模型（选修） / elective
- 先修：23 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance、03 · LLM 组件：Tokenizer、归一化、激活与解码
- 主论文：**Flow Matching for Generative Modeling**（2023）

## 1. 一句话目标

Flow matching/rectified flow 是 Stable Diffusion 3、FLUX 等新一代生成模型的核心训练框架。它把生成看成从噪声到数据的连续流，DiT 则用 Transformer 代替 U-Net。你需要理解连续时间、条件流、Euler/Heun 采样和 Transformer 生成主干。

## 2. 这节的机制实验做什么

从零实现 conditional flow matching：采样 x0~N(0,I) 与 x1~数据，构造线性插值 x_t=(1-t)x0+t x1，回归速度 v=x1-x0；训练一个 2D MLP，比较 Euler/Heun、1/10/50 步采样和不同时间采样分布的质量。再实现一个极小的 DiT block（patchify + adaLN-Zero），用 shape 和梯度测试验证。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `make_two_moons`：生成 n 个双月分布点 (n,2)，noise 为高斯扰动幅度。
- `sinusoidal_embedding`：把 t in [0,1] 映射成 dim 维 sin/cos 向量。
- `VelocityMLP`：输入 (x_t, t)，输出速度 v，用于线性路径 flow matching。
- `sample_times`：uniform 均匀采样；logit_normal 偏向 t≈0.5。
- `flow_matching_loss`：采样 x0~N(0,I) 与 t，构造 x_t=(1-t)x0+t*x1，回归 v=x1-x0。
- `sample_euler`：从 t=0 积分到 t=1：x <- x + dt * v(x,t)。
- `sample_heun`：二阶预测-校正：先用 Euler 预测，再用两端速度平均校正。
- `flow_metrics`：平均最近邻距离与落在数据点 radius 内的比例（仅 2D toy 代理）。
- `PatchEmbed`：用 stride=patch_size 的卷积把图像切成 token。
- `DiTBlock`：无仿射 LN + 6 路调制 + 注意力 + MLP，残差门控初始化为 0。
- `TinyDiT`：patchify + 位置编码 + 若干 adaLN-Zero block + 线性输出速度。
- `total_params`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\01-generation\25-flow-matching-dit\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. Flow matching 与扩散模型的目标分别是什么？时间方向和噪声路径有什么差别？
2. conditional flow matching 的回归目标和真实边缘流的关系是什么？
3. 直线路径/rectified flow 为什么可以用更少步数采样？
4. DiT 如何用 patchify、adaLN-Zero 和时间步条件处理 Transformer？
5. 噪声时间表、guidance、参数化和分辨率如何影响训练稳定性？
6. 为什么生成模型越来越多用 flow matching，而不是 DDPM？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
