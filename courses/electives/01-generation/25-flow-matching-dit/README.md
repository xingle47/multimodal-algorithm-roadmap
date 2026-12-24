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
- [论文原文与阅读提示](paper/README.md)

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

## 原始论文

- **标题**：Flow Matching for Generative Modeling
- **作者**：Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le
- **发表**：ICLR 2023（2023）
- **arXiv**：[abs/2210.02747](https://arxiv.org/abs/2210.02747)
- **PDF**：[arxiv.org/pdf/2210.02747](https://arxiv.org/pdf/2210.02747)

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

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：24 · VQ-VAE、离散 token 与自回归视觉生成](../24-vq-autoregressive-generation/README.md) · [下一站：26 · Florence-2 →](../26-florence-2/README.md)
