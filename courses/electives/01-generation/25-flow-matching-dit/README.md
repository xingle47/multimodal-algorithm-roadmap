# 25 · Flow Matching、Rectified Flow 与 DiT

> G · 生成模型（选修）　｜　选修　｜　主论文：**Flow Matching for Generative Modeling**

> **提示**：本课默认你已做过第 23 课（扩散模型）的 2D DDPM 实验；若没做，先补第 23 课，否则会把 time embedding、采样器混在一起。

## 先修

23 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance、03 · LLM 组件：Tokenizer、归一化、激活与解码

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

Flow matching/rectified flow 是 Stable Diffusion 3、FLUX 等新一代生成模型的核心训练框架。它把生成看成从噪声到数据的连续流，DiT 则用 Transformer 代替 U-Net。你需要理解连续时间、条件流、Euler/Heun 采样和 Transformer 生成主干。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

生成模型要从已知的简单分布（通常是标准高斯）采样，经过变换得到数据分布中的样本。扩散模型把这件事拆成很多个离散时间步：先加噪，再学习每一步去噪。Flow matching 换一个视角：把生成看成一条连续时间的轨迹，学习一个速度场，使样本从噪声分布沿常微分方程（ODE）积分到数据分布。本课要理解：flow matching 与 DDPM 的目标差别；conditional flow matching 的回归目标如何与真实边缘流对应；为什么直线路径和 rectified flow 能用更少步数采样；DiT 如何用 patchify、adaLN-Zero 和时间条件把 Transformer 变成生成主干。机制实验在 2D 双月分布上从零训练速度网络，比较 Euler/Heun、1/10/50 步和不同时间采样分布；再实现一个极小的 DiT，并用形状与梯度检查验证。

## 2. 前置知识

需要知道高斯采样、均方误差（MSE）回归、矩阵乘法和广播、PyTorch 中 `(B, ...)` 张量的 reshape/transpose；需要理解常微分方程的基本含义：给定速度场 $v(x,t)$，从初值 $x_0$ 用数值积分可以得到 $t=1$ 的终点。最好看过 23 课的 DDPM/DDIM，知道扩散模型训练一个网络预测噪声或 score，采样时反复去噪；这样能对照两者在时间方向、参数化、采样器上的区别。Transformer 部分需要注意力、LayerNorm、残差、GELU/SiLU 和时间正弦嵌入，不熟可以先补 02 课。

## 3. 核心概念与公式

设噪声分布 $p_0=\mathcal{N}(0,I)$，数据分布 $p_1$，$t\in[0,1]$。若对每个 $t$ 有一个边际速度场 $v_t(x)$，且轨迹满足 $\frac{dx}{dt}=v_t(x)$，$x_0\sim p_0$，那么从 $t=0$ 积分到 $t=1$ 就能把噪声变成数据。问题在于 $v_t$ 未知。条件流匹配引入一个数据样本 $x_1\sim p_1$，构造条件路径；本课采用线性插值：

$$
x_t=(1-t)x_0+t\,x_1,\qquad x_0\sim\mathcal{N}(0,I),\quad x_1\sim p_1
$$

对固定 $(x_0,x_1)$，这条条件路径的速度是

$$
u_t(x_t\mid x_0,x_1)=\frac{dx_t}{dt}=x_1-x_0
$$

它是常数，与 $t$ 无关，形状 $(B,2)$。用网络 $v_\theta(x_t,t)$ 回归这个目标，损失为

$$
L(\theta)=\mathbb{E}_{t,x_0,x_1}\left\|v_\theta\big((1-t)x_0+t\,x_1,t\big)-(x_1-x_0)\right\|^2
$$

形状上，$x_t$、目标速度和网络输出都是 $(B,2)$。这个损失的最优解是条件期望 $\mathbb{E}[x_1-x_0\mid x_t,t]$；而对条件做期望得到的正是边际速度 $v_t(x)$。也就是说，条件路径本身不必等于真实边缘轨迹，只要对所有条件平均后的速度一致，学习到的网络就能生成正确的边缘分布。这是 CFM 的核心论证，也解释了为什么单条样本的“直线”不等于边缘流直线。

$t$ 的采样分布会改变各时间点的损失权重。本课 `sample_times` 有 uniform（$U(0,1)$）和 logit_normal（$t=\mathrm{sigmoid}(\mathcal{N}(0,1))$，集中在 0.5 附近）两种：uniform 对每个 $t$ 等权，logit-normal 更强调中间时段，而 $t$ 接近 $0$ 或 $1$ 时 $x_t$ 接近纯噪声或纯数据，预测目标相对容易不确定。

Rectified flow 关注路径的直度。线性插值让每个条件路径都是直线，但由于 $x_0$ 与 $x_1$ 独立配对，边际轨迹可能交叉、弯曲；数值积分会因弯曲产生离散化误差，需要更多步。Rectified flow 的做法是用当前模型生成配对、重新回归，逐步把边际路径拉直，于是少量 Euler 步就能达到较好的终点。这里的“straight”是学习拉直之后的结果，不是一次训练自动得到。Flow matching 与 DDPM 都可用回归训练，但 DDPM 通常离散时间、预测噪声 $\varepsilon$（或 $x_0$）并依赖噪声时间表；flow matching 连续时间、直接预测速度、采样是确定性的 ODE 积分。DiT 部分，patchify 把 $(B,3,H,W)$ 用 conv2d(kernel=stride=patch_size) 变成 $(B,N,D)$，$N=(H/p)^2$；每个 token 经 Transformer 后用线性头输出 $p^2C$ 个像素，再拼回图像。adaLN-Zero 用时间条件 $\mathrm{cond}\in\mathbb{R}^{B\times D}$ 产生 6 路向量（$\mathrm{shift}/\mathrm{scale}/\mathrm{gate}$ 各两份），将无仿射 LayerNorm 的 token 调制为 $\mathrm{LN}(x)\cdot(1+\mathrm{scale})+\mathrm{shift}$，并给注意力和 MLP 的残差乘 gate；gate 初始化为 $0$，使 block 初始接近恒等映射。

## 4. 模型结构 / 算法流程与数据流

`VelocityMLP` 输入 $[x_t,\ \mathrm{sinusoidal\_embedding}(t)]$，形状 $(B,2+\mathrm{time\_dim})$，经过若干 Linear+SiLU 输出 $(B,2)$。`sinusoidal_embedding` 先算 $\mathrm{half}=\mathrm{dim}/2$ 个几何频率，输出 $\sin$ 与 $\cos$ 拼接成 $(B,\mathrm{dim})$。训练数据流：取真实 $x_1$ $(B,2)$，采样 $x_0$ $(B,2)$ 与 $t$ $(B,)$，用 `t.view(-1,1)` 广播得到 $x_t$ $(B,2)$，目标 $x_1-x_0$ $(B,2)$，$\mathrm{predict}=\mathrm{model}(x_t,t)$ $(B,2)$，最后 MSE。

采样器从 $x_0\sim\mathcal{N}(0,I)$ 出发。Euler 每步 $t=\mathrm{step}\cdot\Delta t$，$x\leftarrow x+\Delta t\cdot v_\theta(x,t)$，$\Delta t=1/\mathrm{steps}$；Heun 先做一次 Euler 预测 $x_{\mathrm{pred}}$，再在 $t+\Delta t$ 处求速度 $v_2$，用 $x+\Delta t(v_1+v_2)/2$ 校正。两者输出都是 $(B,2)$。

`TinyDiT` 处理 $(B,3,16,16)$：`PatchEmbed` 得到 $(B,16,48)$ 的 token，加可学习位置编码；时间 $t$ $(B,)$ 经 `sinusoidal_embedding` 和 `time_mlp` 得到 $\mathrm{cond}$ $(B,48)$。每个 `DiTBlock` 由 $\mathrm{cond}$ 线性产生 6 路调制，做无仿射 LN、注意力、门控残差，再做一次 LN、MLP、门控残差；最后 `ada_final` 产生 shift/scale 调制并归一化，`head` 输出 $(B,16,p^2C)$，reshape/permute 回 $(B,3,16,16)$。`DiTBlock` 的 `ada` 权重和偏置被初始化为 $0$，因此初始 gate 为 $0$；前向时 attention 分支被门控掉，第一次反向时 `attn` 参数梯度为 $0$ 是预期现象，训练更新后梯度恢复非零。

## 5. 训练目标与推理流程

训练循环：采样时间 $t$、噪声 $x_0$、数据 $x_1$，计算线性路径和目标速度，最小化 MSE；监督只在速度上，不需要类别标签，也不需要去噪时间表。本课训练 1200 步，`flow_metrics` 用“每个采样点到最近真实点的平均距离”（nn_dist）和“最近距离小于 $\mathrm{radius}=0.15$ 的比例”（near_frac）作为 2D 代理指标，它们不是 FID，也不能推广到图像生成评价。

推理只有积分：从高斯噪声出发，按 Euler 或 Heun 迭代，输出终点样本。步数越多，离散化误差通常越小；Heun 是二阶方法，每步要两次网络调用（2 NFE），所以比较步数时要同时看计算量。

## 6. 关键设计取舍与常见误区

第一，条件路径的直线不等于边缘路径的直线；训练目标学的是条件速度的目标条件期望，不能把单个 $x_1-x_0$ 当成真实边际流。第二，Euler 的少步数误差来自积分器，而不是模型“记住了终点”；Heun 用两次前向换精度，一步 Heun 可能优于一步 Euler，但代价翻倍。第三，时间采样分布是训练超参：uniform 对 $t$ 等权，logit-normal 改变权重；端点 $t=0/1$ 附近的目标更容易被数据与噪声主导，训练时要看不同分布对少步采样的影响，不能只比较最终损失。第四，“flow matching 取代 DDPM”不是绝对结论：两者都是回归式生成训练，差别在参数化、路径、采样器和工程取舍；本课 toy 指标不能当作模型优劣证据。第五，DiT 的 adaLN-Zero 初始化使残差门控为 $0$、网络初始接近恒等，因此初始 attention 梯度为 $0$ 是正常现象；如果误以为分支没参与训练，就会做出错误判断。第六，guidance、噪声时间表、参数化（预测 $v/\varepsilon/x_0$）和分辨率都会影响稳定性：classifier-free guidance 在推理时混合条件与无条件速度，放大了对条件和步长的敏感性；分辨率变化会改变 patch 数和位置编码。第七，2D 双月、MLP、$16\times16$ 小图是机制验证，和论文的大规模文本图像生成完全不同，不能声称 SOTA。

## 7. 与本课机制实验的对应

`make_two_moons` 生成 $(n,2)$ 的双月点，噪声幅度 0.05；`VelocityMLP` 是 $(B,2+\mathrm{time\_dim})\to(B,2)$ 的速度网络，结果里参数 37,762；`sample_times` 的两种模式用于比较训练时间分布；`flow_matching_loss` 对应上面 $x_t$ 与 $x_1-x_0$ 的 MSE；`sample_euler`/`sample_heun` 对应采样循环；`flow_metrics` 返回 nn_dist/near_frac。`impl/results.md` 的实际输出可用于读方向：uniform 训练后，Euler 1 步 nn_dist=0.216、near=0.163，10 步降到 0.091、near=0.772，50 步为 0.094、0.765；Heun 1 步已达 0.129、0.663，10/50 步约 0.096、0.758 和 0.095、0.760。logit_normal 训练下 1 步 Euler 为 0.110、0.656，10/50 步约 0.096、0.732 和 0.095、0.750。这些数字说明采样步数和积分器确实影响这个 toy 任务，但不能外推为通用结论。DiT 部分的结果显示 $\mathrm{images}=(4,3,16,16)$、$\mathrm{tokens}=(4,16,48)$、$\mathrm{out}=(4,3,16,16)$，参数 80,640，adaLN-Zero 初始化 $\max|\mathrm{ada.weight}|=0$；首步梯度 image=0.0255、patch=0.3301、attn=0.0000、ada=0.0156、head=0.3755，更新后 ada.weight 最大 1.00e-02、attn_grad=3.87e-03，正好验证了门控初始化与解冻。与论文差异见 `impl/README.md`：这里只是 2D 或小图 toy 机制验证，不是论文复现。

## 8. 自测与论文阅读提示

先合上讲义回答 README 的六个问题：flow matching 与扩散的目标和路径差别；CFM 回归与边缘流的关系；直线路径为何少步；DiT 的 patchify/adaLN-Zero/时间条件；噪声时间表、guidance、参数化、分辨率的影响；为什么越来越多模型使用 flow matching。建议阅读《Flow Matching for Generative Modeling》（arXiv:2210.02747）关于 conditional flow matching 的推导，再读《Flow Straight and Fast》（arXiv:2209.03003）理解 rectification，读 DiT（arXiv:2212.09748）的 adaLN-Zero 和 patchify 设计，最后对照 SD3（arXiv:2403.03206）看工程实践。读时要区分论文的实验规模与本课 toy 规模，能解释 `(B,2)`、`(B,16,48)`、`(B,3,16,16)` 各自的含义，并手算一步 Euler 与 Heun 的差别。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Flow Matching for Generative Modeling
- 作者：Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le
- 发表：ICLR 2023（2023）
- arXiv：<https://arxiv.org/abs/2210.02747>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only flow-matching-dit --papers`）

### 1. 研究背景与问题

生成模型要从简单分布（如标准高斯）采样，再学习一个变换把它推到数据分布。扩散模型把这件事拆成许多时间步：先按噪声时间表加噪，再学习每一步去噪，采样时往往需要成百上千次网络调用。连续归一化流（CNF）则把生成看成常微分方程：给定速度场 $v_t(x)$ 后，从噪声积分到数据；它可以用似然训练，但精确训练通常需要模拟 ODE，计算代价很高。论文要回答的是：能否定义一个不依赖模拟（simulation-free）的训练目标，把 CNF 当作回归问题来训练，并且不再局限于扩散过程给出的概率路径？

难点在于“边缘速度场”未知。若直接回归生成边缘分布 $p_t(x)$ 的向量场 $u_t(x)$，既采样不到 $p_t$ 下的点，也算不出 $u_t(x)$；扩散模型借助数学上可处理的加噪过程回避了这一点。论文的核心思路是：先为每个数据样本构造容易计算的条件路径 $p_t(x\mid x_1)$ 和条件速度场，再证明对这些条件目标做回归，其梯度等价于对未知边缘目标的回归。这样既保留连续时间建模和精确似然，又把训练变成简单的蒙特卡洛回归，还可以选择扩散路径之外的路径，例如最优传输（optimal transport，OT）路径。

### 2. 核心贡献

第一，论文提出 Flow Matching（FM）目标：学习参数化向量场 $v_\theta(x,t)$，使其从噪声分布积分后生成数据分布；损失直接比较 $v_\theta$ 与未知边缘速度 $u_t$。第二，针对 $u_t$ 不可计算的问题，提出条件流匹配（CFM）目标：用固定数据样本 $x_1$ 定义条件概率路径 $p_t(x\mid x_1)$，构造可解析计算的条件向量场 $u_t(x\mid x_1)$；论文证明 FM 与 CFM 对参数 $\theta$ 有相同梯度，因此优化 CFM 等价于优化 FM。第三，给出一般高斯条件路径的构造 $p_t(x\mid x_1)=\mathcal{N}(\mu_t(x_1),\sigma_t(x_1)^2 I)$ 并推导出唯一的条件速度场；该框架把 VE、VP 等扩散路径作为特例，也允许设计新的路径。第四，提出 OT 条件路径，其条件轨迹为直线且速度恒定，通常更易拟合、采样更快；作者在 CIFAR-10 和 ImageNet 多种分辨率上用相同的 U-Net 架构对比 DDPM、Score Matching、ScoreFlow，报告了更好的负对数似然、FID 和更少的函数评估次数，并展示了更快的收敛和条件超分辨率应用。论文没有提出新的网络主干，而是一个与架构无关的概率路径训练框架。

### 3. 方法与结构

设数据分布为 $q(x_1)$，先验 $p_0=\mathcal{N}(0,I)$，时间 $t\in[0,1]$。CNF 由 $\mathrm{d}x_t/\mathrm{d}t=v_\theta(x_t,t)$ 定义，采样就是从 $x_0\sim p_0$ 积分到 $t=1$。若边缘概率路径为 $p_t$，它对应一个未知边缘速度场 $u_t$。原始 FM 目标为

$$
L_{\mathrm{FM}}(\theta)=\mathbb{E}_{t\sim U[0,1],\,x_1\sim q,\,x\sim p_t}\left\|v_\theta(x,t)-u_t(x)\right\|^2 .
$$

由于 $p_t$ 和 $u_t$ 都不可得，论文转而条件化在 $x_1$ 上：构造 $p_t(x\mid x_1)$ 及其向量场 $u_t(x\mid x_1)$，并最小化

$$
L_{\mathrm{CFM}}(\theta)=\mathbb{E}_{t\sim U[0,1],\,x_1\sim q,\,x\sim p_t(\cdot\mid x_1)}\left\|v_\theta(x,t)-u_t(x\mid x_1)\right\|^2 .
$$

定理 1 说明，把条件向量场按 $p_t(x\mid x_1)q(x_1)/p_t(x)$ 加权积分，得到的就是生成边缘路径 $p_t$ 的边缘向量场；定理 2 说明 $\nabla_\theta L_{\mathrm{FM}}=\nabla_\theta L_{\mathrm{CFM}}$。因此训练时只需采样 $x_1$、$t$ 和条件路径上的 $x$，不需要知道 $p_t$ 的积分，也不需要模拟扩散过程。

对高斯条件路径，论文取 $p_t(x\mid x_1)=\mathcal{N}(x\mid\mu_t(x_1),\sigma_t(x_1)^2 I)$，满足 $\mu_0=0,\sigma_0=1$ 以及 $\mu_1=x_1,\sigma_1=\sigma_{\min}$。对应的条件流是仿射变换 $\psi_t(x)=\sigma_t(x_1)x+\mu_t(x_1)$，其唯一条件速度场为

$$
u_t(x\mid x_1)=\frac{\sigma_t'(x_1)}{\sigma_t(x_1)}\bigl(x-\mu_t(x_1)\bigr)+\mu_t'(x_1).
$$

把 $\mu_t$ 和 $\sigma_t$ 换成扩散过程对应的函数，就得到 VE、VP 路径；论文把这些路径也纳入 FM。对于 OT 路径，取 $\mu_t(x_1)=t x_1$ 和 $\sigma_t(x_1)=1-(1-\sigma_{\min})t$，得到

$$
u_t(x\mid x_1)=\frac{x_1-(1-\sigma_{\min})x}{1-(1-\sigma_{\min})t},
$$

以及仿射轨迹 $\psi_t(x_0)=t x_1+(1-(1-\sigma_{\min})t)x_0$。这条条件轨迹是连接两个高斯分布的 OT 位移插值，按构造沿直线、匀速运动；但要注意，这是每个条件样本的轨迹，不是边缘向量场的整体轨迹。训练数据流可以概括为：采样 $x_1$、$x_0$ 和 $t$，由 $x_t=\psi_t(x_0)$ 构造输入，网络预测 $v_\theta(x_t,t)$，MSE 目标是 $x_1-(1-\sigma_{\min})x_0$；采样时只需求解学到的 ODE，例如用 Euler、midpoint 或自适应 dopri5。

### 4. 数据、训练与实验设置

实验使用 CIFAR-10，以及 ImageNet 的 $32\times32$、$64\times64$、$128\times128$ 分辨率做无条件生成；另有条件图像生成实验，将 ImageNet 的 $64\times64$ 图像上采样到 $256\times256$。为公平比较，作者固定 Dhariwal 与 Nichol（2021）的 U-Net 架构，尽量只改变训练目标：基线 DDPM、Score Matching、ScoreFlow 与 FM 使用相同网络和超参数，并允许基线多训练一些迭代以收敛。评价指标为负对数似然 NLL（以 bits per dimension，BPD 计）、样本质量 FID，以及自适应 ODE 求解器达到给定误差容限所需的函数评估次数 NFE（在 50k 样本上取平均）；默认用 dopri5，绝对和相对容差为 $10^{-5}$。论文还用训练过程中的 FID 曲线观察收敛，用 $2\times2$ 棋盘分布的轨迹可视化比较扩散路径与 OT 路径，并在 ImageNet 超分辨率任务中与回归基线和 SR3 比较 FID、IS、PSNR 和 SSIM。主要消融是路径类型：相同的 Flow Matching 分别配扩散路径（VP 路径）与 OT 路径。

### 5. 主要结果与证据

在相同 U-Net 条件下，FM 使用 OT 路径在 CIFAR-10 上取得 NLL 2.99 BPD、FID 6.35、NFE 142，对照 DDPM 为 3.12、7.48、274，Score Matching 为 3.16、19.94、242，ScoreFlow 为 3.09、20.78、428；在 ImageNet $32\times32$ 上，FM-OT 为 3.53 BPD、FID 5.02、NFE 122，DDPM 为 3.54、6.99、262；在 ImageNet $64\times64$ 上，FM-OT 为 3.31、14.45、138，DDPM 为 3.32、17.36、264。这组数字同时说明似然、样本质量和采样计算量三个维度上的改进，并显示只更换为 OT 条件路径也有稳定收益：CIFAR-10 上 FM 配扩散路径的 FID 为 8.06，而配 OT 路径为 6.35；ImageNet $32\times32$ 上二者分别为 6.37 和 5.02。在 ImageNet $128\times128$ 上，FM-OT 报告 NLL 2.90 BPD、FID 20.9，论文称在无条件模型中达到当时最好的 FID 之一（把使用自监督条件信息的 IC-GAN 列为例外）。

采样效率方面，论文显示 OT 路径的条件轨迹不会像扩散路径那样“越过”终点再折返，轨迹更直；在相同 NFE 下曲率更小，FID 随 NFE 的曲线更优。训练效率方面，论文报告 FM 的验证 FID 下降更快：在 ImageNet $128\times128$ 上，FM-OT 使用 500k 次迭代、batch size 1.5k、模型比对照大约 25%，而 Dhariwal 与 Nichol 的扩散模型训练 4.36m 次迭代、batch size 256；作者据此认为 FM 收敛更快，不过比较中模型、batch 和数据吞吐并不完全相同，应结合这些条件理解。条件生成方面，$64\times64$ 到 $256\times256$ 的超分辨率实验中，FM-OT 的 FID 为 3.4、IS 为 200.8，SR3 为 5.2、180.1；FM-OT 的 PSNR 24.7、SSIM 0.747 略低于 SR3 的 26.4、0.762，说明它在这里更偏向分布质量和多样性而不是逐像素保真。这些结果支持“路径设计会影响采样效率与生成质量”的论点，但实验规模主要是 CIFAR-10 和最高 $128\times128$ 的无条件图像，不能直接推断大规模文本到图像的表现。

### 6. 局限与影响

论文最值得注意的局限是：OT 路径只在条件分布层面是直的最优传输，边缘速度场由条件速度场加权平均得到，论文明确说明这并不保证边缘流是 OT 解；不同条件轨迹之间仍可能交叉、弯曲，因此高 NFE 和数值积分误差的问题并没有从根本上消失。这直接催生了后续的 rectified flow：先用当前模型生成配对，再做 reflow 使边缘路径变直。其次，论文主要构造高斯条件路径和连续数据，离散数据、非高斯路径和更一般的核函数被留作未来工作；实验也集中在 CIFAR-10/ImageNet 的像素图像和 U-Net，尚未展示大规模文本到图像或视频生成。

在推理上，FM 仍然需要数值积分，采样成本取决于向量场的学习效果和 ODE 求解器；少步数时的误差不能仅靠训练目标消除。论文的似然和 FID 比较也有边界：FID 是感知指标，不能完全反映分布覆盖；CIFAR-10 的 FID 偏高被作者归因于架构未针对该数据集优化；训练和采样计算量的比较需要结合 NFE、batch size、模型大小和训练步数一起看。

影响方面，FM/CFM 把连续生成从“设计扩散过程”转为“设计概率路径 + 回归条件向量场”，使训练可以 simulation-free 地扩展到高维，也让非扩散路径成为合法选择。后续的 rectified flow 直接采用了这一条件流匹配视角，通过 reflow 实现少步生成；SD3 等文生图模型采用 rectified flow 训练；DiT 则把生成主干换成 Transformer 并使用 adaLN-Zero 处理时间条件，是标题中另一条后续线索（并非本文提出）。此外，扩散模型中的 VP/VE 路径被本文统一为特例，这也改变了研究者理解和比较扩散目标的方式。

### 7. 阅读路线与思考题

阅读时先抓住第 2、3 节的三条主线：边缘流与条件流的关系（定理 1）、FM 与 CFM 梯度相同（定理 2）、以及高斯路径的闭式速度（定理 3）。然后再看第 6 节的表 1 和图 5，比较 OT 与扩散路径在 NFE、FID 和训练曲线上的差异；附录 A 的证明和附录 E 的训练细节可用来核对公式与实现。读完本文，建议接着读《Flow Straight and Fast》（rectified flow）理解 reflow，再读 DiT 的 adaLN-Zero、patchify 与时间条件设计，最后对照 SD3 等使用 rectified flow 的大规模模型；课程 README 的“扩展论文”和“官方资源”中列出的官方实现和延伸资料也可用于对照。

课堂实验层面，先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`，但要注意 `impl/` 是 2D 双月和小图机制实验，不能把其中的 toy 指标当作论文的 FID/NLL；标题中提到的 Rectified Flow 与 DiT 也是后续延伸，不是本文的实验内容。思考题：为什么说 CFM 的条件路径是直线，不代表边缘路径也是直线？请写出 VP 路径和 OT 路径的 $\mu_t,\sigma_t$ 并比较它们的 $u_t$；为什么 OT 路径在少步数下更有优势？FM 与 DDPM 的训练目标和采样方式分别差在哪里？如果数据是离散 token，需要改动公式中的哪些部分？阅读时还要注意：论文报告的是相同 U-Net 下的受控比较，哪些结论可以推广到更大模型和文生图，哪些还需要额外证据？

## 扩展论文

- [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow (2209.03003)](https://arxiv.org/abs/2209.03003)
- [Scalable Diffusion Models with Transformers (2212.09748)](https://arxiv.org/abs/2212.09748)
- [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (2403.03206)](https://arxiv.org/abs/2403.03206)
- [Flow Matching Guide and Code (2412.06264)](https://arxiv.org/abs/2412.06264)

## 官方资源

- [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching)
- [facebookresearch/DiT](https://github.com/facebookresearch/DiT)
- [Hugging Face Diffusers Flow Matching](https://huggingface.co/docs/diffusers/index)

## 学习仓库与补充资料

- [Stable Diffusion 3 论文](https://arxiv.org/abs/2403.03206)
- [Rectified Flow 项目](https://github.com/gnobitab/RectifiedFlow)
- [DiT 官方仓库](https://github.com/facebookresearch/DiT)

## 读完要能回答

1. Flow matching 与扩散模型的目标分别是什么？时间方向和噪声路径有什么差别？
2. conditional flow matching 的回归目标和真实边缘流的关系是什么？
3. 直线路径/rectified flow 为什么可以用更少步数采样？
4. DiT 如何用 patchify、adaLN-Zero 和时间步条件处理 Transformer？
5. 噪声时间表、guidance、参数化和分辨率如何影响训练稳定性？
6. 为什么生成模型越来越多用 flow matching，而不是 DDPM？

## 机制实验（本地可跑）

从零实现 conditional flow matching：采样 x0~N(0,I) 与 x1~数据，构造线性插值 x_t=(1-t)x0+t x1，回归速度 v=x1-x0；训练一个 2D MLP，比较 Euler/Heun、1/10/50 步采样和不同时间采样分布的质量。再实现一个极小的 DiT block（patchify + adaLN-Zero），用 shape 和梯度测试验证。

## 真实任务（作品集）

在 CIFAR-10 或小图像集上训练一个小 DiT/Flow Matching 模型，比较与 DDPM 在相同参数量、步数下的生成质量/训练稳定性/采样时间；或加载 SD3/FLUX 做推理，记录 patch 数、显存和采样步数。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：24 · VQ-VAE、离散 token 与自回归视觉生成](../24-vq-autoregressive-generation/README.md) · [下一站：26 · Florence-2 →](../26-florence-2/README.md)
