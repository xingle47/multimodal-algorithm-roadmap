# 39 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy

> E · 3D、具身与 Agent（选修）　｜　选修　｜　主论文：**OpenVLA: An Open-Source Vision-Language-Action Model**

> **提示**：5090 单卡适合做 OpenVLA/Octo 的 LoRA 和离线分析，不适合完整多机器人预训练。重点理解动作表示和评测闭环。

## 先修

15 · LLaVA

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

VLA 把 VLM 从“回答问题”推向“控制机器人”：输入图像+语言指令+本体状态，输出动作（连续或离散 token）。它需要同时处理感知、动作空间、数据采集、时序和闭环安全，是多模态算法里最接近物理世界的一支。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

VLM 回答文本问题，VLA 要在连续的感知-动作循环里控制机器人：输入图像、语言指令和本体状态，输出动作。动作该连续回归还是离散 token？该一次预测一个动作还是一个动作块？如何表示多模态动作分布？离线模仿学习只看 MSE 为什么不够？本课用合成 2D 轨迹比较连续回归、分位 token、action chunking 与 Diffusion Policy，并强调闭环评测。

## 2. 前置知识

- VLM/Transformer 基础：图像与文本特征拼接。
- 监督学习：MSE 回归、交叉熵分类。
- 动作归一化与动作空间：qpos、末端位姿、夹爪等，本课简化为 2 维位移。
- 扩散模型：前向加噪、噪声预测、反向采样。
- 闭环控制：观测$\to$动作$\to$环境更新$\to$再观测，以及误差累积。

## 3. 核心概念与公式

动作表示：连续动作 $a\in\mathbb{R}^{d_a}$；归一化 $a_n=a/s$（本课 $s=2.0$）；离散化用每维分位边界 $q_{d,k}$（$k=0,\dots,B$）把 $a$ 映射到 bin，解码取区间中心。token 模型输出每维 $B$ 类的 logits，训练用交叉熵；连续模型输出实数，训练用 MSE。普通 VLA 会把动作 token 接在 VLM 词表里生成，bin 数决定量化误差与序列长度。

action chunking：每次预测 $a_{t:t+H}$，执行 $H$ 步（或按控制频率执行），再重规划。教师块用 delta/remaining 复制 $H$ 次；remaining 是剩余步数，$\text{phase}=\text{remaining}/\text{HORIZON}$ 给模型阶段信息。块越长，决策频率越低、误差累积可能减少，但对环境变化的反应变慢。

Diffusion Policy：前向 $q(x_t\mid x_0)=\mathcal{N}(\sqrt{\bar{\alpha}_t}x_0,(1-\bar{\alpha}_t)I)$，训练噪声预测 $\epsilon_\theta(x_t,t,\text{obs})\approx\epsilon$，使用 MSE；采样从 $x_T\sim\mathcal{N}(0,I)$ 反向逐步去噪，最终得到动作块。扩散能表示多模态动作分布（例如绕障碍左右都行），而 MSE 会回归到平均、做出不可行动作。本课用 DDPM 的简化实现，时间步嵌入用正弦编码。

## 4. 模型结构 / 算法流程与数据流

make_vla_data 生成起点 $(N,2)$、四个候选目标角落、one-hot 指令 $(N,4)$、delta、合成图 $(N,1,16,16)$。render_vla_image 把起点和四个角画成高斯斑点，指令决定目标。VLAHead 输入方面：图像经卷积编码成 64 维，拼接 $\text{state}(2)$、$\text{instruction}(4)$、$\text{phase}(1)$ 得 71 维；两层 SiLU MLP 后接输出头，连续模式输出 $(B,H,2)$，离散模式输出 $(B,H,2,\text{Bnum})$。rollout_distance 按块重规划执行 steps；first_action_mse 只比较首步；discrete_token_accuracy 比较 token。

Diffusion 分支：ObsEncoder 把 71 维观测映射到 obs_dim=32；DPEpsNet 输入带噪动作块 $x_t$ $(B,2H)$、时间正弦嵌入 $(B,16)$ 和 obs $(B,32)$，输出同形状噪声；train_diffusion_policy 采样 $t$、加噪、计算 MSE；diffusion_sample_actions 反向 20 步得到 $(N,H,2)$。

## 5. 训练目标与推理流程

连续头训练使用 $\mathrm{mse}(\text{pred},\mathrm{normalize}(\text{teacher}))$；离散头使用 $\mathrm{CE}(\text{pred},\text{encode\_actions}(\text{teacher},\text{bounds}))$；教师块按剩余步数分配。扩散训练使用 $\epsilon$ 回归。run.py 训练 400 步、batch=128，扩散 3000 步；闭环评测的 success 定义为末态距离 $<0.15$。结果（toy）：cont_h1 成功 0.789、cont_h8 成功 0.992；disc_h1_b8/b32/b128 成功 0.355/0.246/0.047，token_acc 0.885/0.369/0.068；disc_h8_b32 成功 0.727；diffusion 成功 0.180。可以看到 chunk=8 的连续头更好、离散头 bin 增大不一定更好（固定训练预算下分类更难）、扩散在本小数据/少步数下不占优，这些都不是普适结论。

## 6. 关键设计取舍与常见误区

连续回归精度高、实现简单，但遇到多模态动作分布会平均化；离散 token 能直接复用 LLM 的词表与交叉熵，但引入量化误差、序列变长，bin 数需要与数据尺度匹配；action chunking 降低规划频率和误差累积，但降低响应性，horizon 需要与任务动态匹配；Diffusion/flow 能表达多模态、训练稳定，但采样慢、数据需求大。常见误区：只看动作 MSE 不看闭环成功率；离线数据与部署的频率/坐标系不一致；忘记反归一化；相机与本体状态时间戳错位；评估集与训练集同分布导致虚高；没有机器人却说“学会控制”。安全上要限幅、急停、在线监控，仿真中验证后再上真机。

## 7. 与本课机制实验的对应

core.py 提供 make_vla_data、render_vla_image、normalize_actions/denormalize_actions、make_teacher_chunks、build_quantile_bins、encode_actions/decode_actions、VLAHead、rollout_distance、first_action_mse、discrete_token_accuracy、ObsEncoder、sinusoidal_embedding、linear_beta_schedule、q_sample、DPEpsNet、diffusion_sample_actions。run.py 的 train_vla_head、train_diffusion_policy、main 完整串联对照。可做消融：固定 400 步改 H=1/2/4/8；固定 H 改 bin；去掉 phase；把连续头换成分类；比较 diffusion 采样步数与动作 MSE/末态距离；检查成功阈值 0.15 是否过严。

## 8. 自测与论文阅读提示

用 3 句回答：连续 vs 离散的取舍；动作 chunking/action horizon 如何影响控制频率与误差；扩散为何能建模多模态动作；数据对齐与归一化的坑；为什么动作 MSE 不够。阅读 OpenVLA（arXiv:2406.09246）重点看 VLM 动作 token 化、训练数据与评测；配套读 RT-1（2212.06817）、RT-2（2307.15818）、Diffusion Policy（2303.04137）、Octo（2405.12213）、$\pi_0$（2410.24164）。注意区分论文的离线指标和真实闭环成功率，不要把本课 2D 玩具结果外推到机器人。

## 原始论文

- **标题**：OpenVLA: An Open-Source Vision-Language-Action Model
- **作者**：Moo Jin Kim 等（OpenVLA / Stanford 等）
- **发表**：CoRL 2024（2024）
- **arXiv**：[abs/2406.09246](https://arxiv.org/abs/2406.09246)
- **PDF**：[arxiv.org/pdf/2406.09246](https://arxiv.org/pdf/2406.09246)

## 扩展论文

- [RT-1: Robotics Transformer for Real-World Control at Scale (2212.06817)](https://arxiv.org/abs/2212.06817)
- [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control (2307.15818)](https://arxiv.org/abs/2307.15818)
- [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion (2303.04137)](https://arxiv.org/abs/2303.04137)
- [Octo: An Open-Source Generalist Robot Policy (2405.12213)](https://arxiv.org/abs/2405.12213)
- [π0: A Vision-Language-Action Flow Model for General Robot Control (2410.24164)](https://arxiv.org/abs/2410.24164)

## 官方资源

- [OpenVLA 官方仓库](https://github.com/openvla/openvla)
- [OpenVLA 项目页](https://openvla.github.io/)
- [Hugging Face OpenVLA 模型](https://huggingface.co/openvla/openvla-7b)

## 学习仓库与补充资料

- [RT-2 项目页](https://robotics-transformer2.github.io/)
- [Diffusion Policy 官方仓库](https://github.com/real-stanford/diffusion_policy)
- [Octo 项目](https://github.com/octo-models/octo)

## 读完要能回答

1. 动作空间是连续回归还是离散 token？离散化粒度如何影响精度？
2. RT-2 为什么把 VLM 的文本输出改成动作 token？
3. 动作 chunking 和 action horizon 如何影响闭环控制频率和误差累积？
4. Diffusion Policy 为什么用扩散/flow 来建模多模态动作分布？
5. 机器人数据的相机、本体状态、动作归一化和时间对齐有哪些坑？
6. 离线模仿学习的评测为什么不能只看动作 MSE？

## 机制实验（本地可跑）

实现一个最小 VLA 动作头：把 7 维连续动作归一化后离散成 token（或分位数 bin），用图像/文本特征预测动作 token；在合成的 2D 轨迹数据上比较连续 MSE、离散交叉熵和 action chunking 的误差。实现一个简单 Diffusion Policy 在 2D 轨迹上的训练/采样。

## 真实任务（作品集）

用 OpenVLA/Octo 加载一个开放 demo 数据集做离线评估（动作误差/成功率）；若有仿真环境，跑 20 次闭环任务，记录成功率、推理延迟、GPU 显存和失败类型。没有机器人时不要声称“学会了控制”。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：38 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM](../38-3d-vision/README.md) · [下一站：40 · GUI Agent：屏幕理解、GUI Grounding 与长程操作 →](../40-gui-agent/README.md)
