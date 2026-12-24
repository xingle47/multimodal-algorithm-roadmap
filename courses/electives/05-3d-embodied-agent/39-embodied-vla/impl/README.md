# 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`39`
- 阶段/性质：E · 3D、具身与 Agent（选修） / elective
- 先修：15 · LLaVA
- 主论文：**OpenVLA: An Open-Source Vision-Language-Action Model**（2024）

## 1. 一句话目标

VLA 把 VLM 从“回答问题”推向“控制机器人”：输入图像+语言指令+本体状态，输出动作（连续或离散 token）。它需要同时处理感知、动作空间、数据采集、时序和闭环安全，是多模态算法里最接近物理世界的一支。

## 2. 这节的机制实验做什么

实现一个最小 VLA 动作头：把 7 维连续动作归一化后离散成 token（或分位数 bin），用图像/文本特征预测动作 token；在合成的 2D 轨迹数据上比较连续 MSE、离散交叉熵和 action chunking 的误差。实现一个简单 Diffusion Policy 在 2D 轨迹上的训练/采样。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `make_vla_data`：生成起点、四个候选目标、指令 one-hot、目标增量和合成图像。
- `render_vla_image`：用高斯斑点把起点和四个候选目标画成单通道合成图；指令决定选哪个目标。
- `normalize_actions`：把世界坐标动作增量缩放到固定尺度。
- `denormalize_actions`：把归一化动作还原为世界坐标增量。
- `make_teacher_chunks`：每步指令为 delta/remaining，重复 horizon 次；remaining>=horizon 时不会越界。
- `build_quantile_bins`：对每个动作维度独立计算 num_bins+1 个分位边界。
- `encode_actions`：用每维内部边界做 bucketize，返回 (N,H,2) 的整数 token。
- `decode_actions`：取每个 bin 的区间中心作为反量化动作。
- `make_conv_encoder`：合成图 -> 64 维图像特征。
- `VLAHead`：见代码中的行注释
- `rollout_distance`：按动作块重规划执行 steps 步，返回每个样本到目标的 L2 距离。
- `first_action_mse`：在初始观测（剩余 HORIZON 步）上比较首步动作与世界坐标真值的 MSE。
- `discrete_token_accuracy`：统计初始阶段动作 token 的逐位 argmax 准确率。
- `ObsEncoder`：见代码中的行注释
- `sinusoidal_embedding`：把整数时间步映射为 dim 维向量。
- `linear_beta_schedule`：返回 beta、alpha 和累计 alpha_bar。
- `q_sample`：x_t = sqrt(alpha_bar) x0 + sqrt(1-alpha_bar) noise。
- `DPEpsNet`：见代码中的行注释
- `diffusion_sample_actions`：从高斯噪声反向去噪，返回 (N,H,2) 的归一化动作块。
- `total_params`：返回可训练参数总数。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\05-3d-embodied-agent\39-embodied-vla\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 动作空间是连续回归还是离散 token？离散化粒度如何影响精度？
2. RT-2 为什么把 VLM 的文本输出改成动作 token？
3. 动作 chunking 和 action horizon 如何影响闭环控制频率和误差累积？
4. Diffusion Policy 为什么用扩散/flow 来建模多模态动作分布？
5. 机器人数据的相机、本体状态、动作归一化和时间对齐有哪些坑？
6. 离线模仿学习的评测为什么不能只看动作 MSE？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
