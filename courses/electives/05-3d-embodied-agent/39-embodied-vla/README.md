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
- [原始论文详解](paper/README.md)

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：OpenVLA: An Open-Source Vision-Language-Action Model
- 作者：Moo Jin Kim 等（OpenVLA / Stanford 等）
- 发表：CoRL 2024（2024）
- arXiv：<https://arxiv.org/abs/2406.09246>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only embodied-vla --papers`）

### 1. 研究背景与问题

视觉-语言-动作（VLA）模型把视觉感知、语言指令和机器人动作统一到一个模型中。此前的机器人策略通常针对单一任务、单一机器人本体训练，数据效率和泛化能力有限；而视觉语言模型（VLM）虽然具备强大的语义理解，却不能直接输出机器人动作。RT-1、RT-2 等工作展示了用大规模机器人数据训练 VLA 的潜力，但 RT-2 等模型规模大、未开源，社区难以复现和微调。OpenVLA 要回答的是：能否训练一个开源的、7B 参数级别的 VLA，在多种机器人本体和任务上取得有竞争力的结果，并且能通过少量示范微调到新任务？论文的核心设计包括：以 Prismatic VLM 为骨干（Llama 2 7B + DINOv2 + SigLIP），把连续动作离散成 token，用 Open X-Embodiment 的约 97 万条机器人轨迹训练，并开源模型、代码和数据。论文还关心：动作应该如何 token 化？视觉编码器如何选择？微调需要多少示范？这些设计对成功率有什么影响？

### 2. 核心贡献

- 提出 OpenVLA：一个开源的 7B 参数 VLA，基于 Prismatic VLM（Llama 2 7B + DINOv2 + SigLIP），在约 97 万条机器人轨迹上训练。
- 设计动作 token 化方案：把每个动作维度离散成 256 个 bin，用语言模型词表中的 token 表示，从而用自回归下一 token 预测训练 VLA。
- 在多种机器人本体和任务上评测，报告 OpenVLA 以 7B 参数超过 55B 的 RT-2-X，并展示少量示范微调的能力。
- 开源模型、代码和训练数据，降低 VLA 研究的门槛。
- 分析视觉编码器、动作 token 化、训练数据规模和微调策略等设计选择的影响。

### 3. 方法与结构

OpenVLA 的输入是当前观测图像 $I_t$、语言指令 $l$ 和机器人本体状态（可选），输出是动作 $a_t$。模型骨干是 Prismatic VLM：视觉部分由 DINOv2 和 SigLIP 两个编码器组成，它们的特征拼接后经 projector 映射到语言模型；语言模型是 Llama 2 7B。动作表示是关键：连续动作 $a\in\mathbb{R}^{d_a}$ 的每一维被归一化到 $[-1,1]$，再离散成 256 个 bin：

$$
b_k = \left\lfloor \frac{a_k - a_{\min}}{a_{\max}-a_{\min}} \cdot 255 \right\rceil
$$

每个 bin 对应语言模型词表中的一个 token（论文使用词表中较少出现的 256 个 token 作为动作 token）。一个 7 维动作（如末端位移、旋转和夹爪）对应 7 个动作 token，模型用自回归方式依次预测这些 token。训练目标是标准的下一 token 交叉熵：

$$
\mathcal{L} = -\sum_{t=1}^{T}\log p_\theta(y_t \mid y_{<t}, I, l)
$$

其中 $y$ 是动作 token 序列。推理时，模型根据图像和指令生成动作 token，再反离散化成连续动作，交给机器人执行。OpenVLA 的训练数据来自 Open X-Embodiment（OXE），约 97 万条机器人轨迹，覆盖多种机器人本体和任务；训练时使用图像增强、动作归一化和多任务混合。微调时，论文使用 LoRA 在少量示范（约 10 到 150 条）上适配新任务，保持大部分预训练参数不变。数据流上，图像经 DINOv2/SigLIP 编码，与语言指令拼接后送入 Llama 2，模型输出动作 token；动作 token 被解码成机器人控制指令。与 RT-2 等模型相比，OpenVLA 的视觉编码器使用 DINOv2 + SigLIP 的组合，而不是单一的 ViT；动作 token 化使用固定的 256 bin，而不是连续回归或扩散。论文还讨论了动作 token 的顺序、bin 的数量、视觉编码器的选择对成功率的影响。

### 4. 数据、训练与实验设置

OpenVLA 的训练数据是 Open X-Embodiment 数据集中的约 97 万条机器人轨迹，覆盖多种机器人本体和任务。训练时，模型以图像、语言指令和动作 token 为输入输出，使用下一 token 预测损失；动作被归一化并离散成 256 个 bin。训练使用大规模 GPU 集群，模型参数量约 7B。评测分为两类：一是多任务评测，在多种机器人本体和任务上比较 OpenVLA 与 RT-2-X、Octo 等基线；二是微调评测，用少量示范（约 10 到 150 条）在新任务上微调，比较微调前后的成功率。基线包括 RT-2-X（55B）、Octo、以及针对单一任务训练的模仿学习策略。评测指标是任务成功率，任务涵盖抓取、放置、开关抽屉、堆叠等。论文还做了设计消融：视觉编码器（DINOv2 + SigLIP 与单一编码器）、动作 token 化（bin 数量、动作维度顺序）、训练数据规模、微调方式（全量微调与 LoRA）。需要说明，OpenVLA 的评测是真实机器人或仿真环境中的闭环任务，不是离线动作 MSE；课程 `impl/` 中的 2D 轨迹实验只是帮助理解连续/离散动作、action chunking 和扩散策略，不能当作 OpenVLA 的论文指标。

### 5. 主要结果与证据

论文报告 OpenVLA 在多种机器人本体和任务上取得了有竞争力的结果：以 7B 参数超过 55B 的 RT-2-X，论文报告在 29 个任务上绝对成功率提升约 16.5%，同时模型规模约为 RT-2-X 的七分之一。这个结果说明：大规模机器人数据 + 合适的视觉编码器 + 动作 token 化，可以在较小模型上取得强性能。微调实验显示，OpenVLA 可以用约 10 到 150 条示范通过 LoRA 适配新任务，成功率明显提升；这说明预训练 VLA 可以作为通用机器人策略的起点。消融实验显示：DINOv2 + SigLIP 的组合优于单一视觉编码器；动作 token 化的 bin 数量和动作维度顺序会影响成功率；训练数据规模和多样性对泛化很重要；LoRA 微调在少量示范下比全量微调更稳定。论文还展示了定性例子：OpenVLA 能够根据语言指令执行抓取、放置、开关等动作，并在不同机器人本体上迁移。失败案例包括：需要精细操作、长程规划、触觉反馈或超出训练分布的任务。总体证据链是“开源 7B VLA—大规模 OXE 训练—多本体评测—少量示范微调—设计消融”，支撑了论文的核心主张。

### 6. 局限与影响

OpenVLA 的局限包括：第一，动作离散化带来量化误差，256 个 bin 对高精度操作可能不够；第二，自回归生成动作 token 的推理速度较慢，难以满足高频控制；第三，训练数据以抓取/放置等桌面任务为主，对长程任务、精细操作、触觉和多模态反馈覆盖不足；第四，模型规模 7B 仍然较大，部署到机器人边缘设备需要量化或蒸馏；第五，评测主要在特定机器人本体和任务上，跨本体、跨场景泛化仍需验证；第六，动作 token 化依赖语言模型词表，动作空间变化时需要重新设计。影响方面，OpenVLA 是开源 VLA 的代表性工作，推动了社区对“开源机器人基础模型”的研究；后续工作（如 OpenVLA-OFT、$\pi_0$、Octo 等）在动作表示、推理速度、扩散/流匹配和长程任务上继续改进。它也提醒工程实践：VLA 的成功不仅取决于模型结构，还取决于数据质量、动作归一化、机器人本体差异和闭环评测；离线动作 MSE 不能替代真实闭环成功率。课程中把 OpenVLA 与 RT-1、RT-2、Diffusion Policy 放在一起，是为了让读者理解连续回归、离散 token、action chunking 和扩散策略在动作建模上的取舍。

### 7. 阅读路线与思考题

建议先读摘要和引言，理解 OpenVLA 的开源定位和 7B 规模；再读方法部分，写出视觉编码器、动作 token 化和训练目标；然后看 OXE 数据与评测设置，最后对照 RT-2-X、Octo 的结果和微调实验。阅读时把 OpenVLA 与 RT-1、RT-2、Diffusion Policy 对照：RT-1 用 Transformer 处理图像和动作，RT-2 把动作当文本 token，Diffusion Policy 用扩散模型建模多模态动作分布。思考题：为什么把连续动作离散成 token？bin 数量如何影响精度和序列长度？DINOv2 + SigLIP 的组合为什么比单一编码器好？少量示范微调为什么有效？自回归动作生成的推理速度如何影响闭环控制？动作 MSE 和闭环成功率为什么不是一回事？把这些问题与课程 `impl/` 中的 `VLAHead`、`make_teacher_chunks`、`build_quantile_bins`、`rollout_distance` 和 `diffusion_sample_actions` 对应起来，观察连续头、离散头、action chunking 和扩散分支的差异。扩展阅读见课程 README 的“扩展论文”和“官方资源”。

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

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：38 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM](../38-3d-vision/README.md) · [下一站：40 · GUI Agent：屏幕理解、GUI Grounding 与长程操作 →](../40-gui-agent/README.md)
