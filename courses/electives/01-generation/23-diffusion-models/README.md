# 23 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance

> G · 生成模型（选修）　｜　选修　｜　主论文：**Denoising Diffusion Probabilistic Models**

> **提示**：先把概率视角的 q(x_t|x_0) 和 epsilon loss 推清楚；不要一上来就抄 U-Net。

## 先修

01 · 基础诊断（数学·PyTorch·评测）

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

统一多模态模型里的图像生成、视频生成和离散扩散都建立在去噪/分数匹配上。不学 DDPM 的加噪过程、训练目标和采样器，读 Show-o/Janus/DiT 只能停留在结构图。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

扩散模型是当前图像、视频和部分离散生成模型的底座。统一多模态模型里的图像生成、视频生成和“离散扩散”都建立在同一种思想：先把数据逐步加噪，再学习一个网络从噪声里把数据“去”回来。不学清楚 DDPM 的加噪过程、训练目标和采样器，读 Show-o、Janus、DiT 这类工作就只能停留在结构图上。本课用 2D toy 数据（双月分布）从零实现：线性 beta 调度、前向加噪的闭式采样 `q_sample`、epsilon 预测的回归损失、DDPM 祖先采样、DDIM 确定性采样和 classifier-free guidance（CFG），并比较采样步数与引导权重对样本质量的影响。学完要能回答：前向加噪 $q(x_t\mid x_0)$ 为什么能闭式写成高斯；训练目标是预测 epsilon 还是直接预测 $x_0$，两者如何换算；DDPM 的变分下界每一项对应什么直觉；DDIM 为什么能少步数采样，它改变的是边缘分布还是生成轨迹；CFG 的 $w$ 如何影响多样性与条件一致性；score matching、SDE 和潜空间扩散之间是什么关系。

## 2. 前置知识

需要知道高斯分布、期望、独立随机变量之和仍为高斯；理解“重参数化”技巧（用标准噪声 $\varepsilon$ 表示采样），会用平方误差做回归。还要懂最大似然/变分下界的基本思想：直接优化 $\log p(x)$ 难，就优化它的下界，把隐变量积分分解成多个 KL。需要会读 PyTorch 的 `nn.Linear`、`nn.Embedding`、`torch.cumprod`、`randn`、`cdist`、`log_softmax` 和简单的 MLP。对生成模型来说，最好知道“潜变量模型”和“去噪得分匹配”的直觉，但本课会从公式重新推导。数学上要能耐心接受“时间步 $t$ 是 $0,\dots,T-1$ 的整数，$\beta_t$ 是预设的噪声强度”这一设定；不需要先学 U-Net 或注意力。

## 3. 核心概念与公式

给定预设的方差调度 $\beta_1,\dots,\beta_T$（本课 $T=200$，线性从 $10^{-4}$ 到 $0.02$），定义 $\alpha_t=1-\beta_t$、$\bar{\alpha}_t=\prod_{s=1}^{t}\alpha_s$。前向过程每一步加一点高斯噪声：

$$
x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon_t,\qquad \varepsilon_t\sim\mathcal{N}(0,I)
$$

由于高斯的可加性，从 $x_0$ 直接采样任意 $t$ 的分布是闭式的：

$$
q(x_t\mid x_0) = \mathcal{N}\left(\sqrt{\bar{\alpha}_t}\,x_0,\ (1-\bar{\alpha}_t)I\right)
$$

等价地 $x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon$，$\varepsilon\sim\mathcal{N}(0,I)$。这就是代码 `q_sample` 的一行：`alpha_bar.sqrt() * x0 + (1-alpha_bar).sqrt() * noise`。闭式成立的关键是每一步都是线性高斯变换，多个独立高斯之和仍是高斯，因此不必递归模拟 $t$ 步。

训练目标：用网络 $\varepsilon_\theta(x_t,t,y)$ 预测当初加入的噪声。最常用的简化损失是

$$
L_{\mathrm{simple}} = \mathbb{E}_{x_0,t,\varepsilon}\left[\left\|\varepsilon - \varepsilon_\theta(x_t,t,y)\right\|^2\right]
$$

其中 $t$ 从 $0,\dots,T-1$ 均匀采样。实践中也可以预测 $x_0$ 或速度 $v$；它们可以互相换算。由 $x_t$ 的定义，

$$
\hat{x}_0 = \frac{x_t - \sqrt{1-\bar{\alpha}_t}\,\varepsilon_\theta}{\sqrt{\bar{\alpha}_t}}
$$

预测 $\varepsilon$ 等价于预测“去噪方向”，在高噪声时段更稳定；预测 $x_0$ 则更直接地靠近数据空间，具体选哪种与参数化、损失权重和训练稳定性有关。DDPM 原论文从变分下界推出这个目标，并发现去掉逐时间步权重后的简化损失效果更好；下界各项的直觉是：$t$ 小时的项更像“重建细节”，$t$ 大时的项更像“从纯噪声预测分布”，中间的项负责逐步去噪。

反向采样：给定 $x_t$，DDPM 用网络预测的 $\varepsilon$ 构造后验均值

$$
\mu_\theta = \frac{x_t - \dfrac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\varepsilon_\theta}{\sqrt{\alpha_t}}
$$

再按方差 $\beta_t$ 加一点噪声得到 $x_{t-1}$（最后一步通常不加噪）。所以 DDPM 是随机采样，走一条随机的去噪轨迹。

DDIM 重新参数化：先从 $x_t$ 估计 $\hat{x}_0$（公式同上），再定义

$$
x_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\,\hat{x}_0 + \sqrt{1-\bar{\alpha}_{t-1}}\,\varepsilon_\theta
$$

当取 $\eta=0$ 时（本课），DDIM 没有额外随机噪声，给定初始噪声后生成轨迹是确定的。它来自一个非马尔可夫的前向过程，但其边缘分布 $q(x_t\mid x_0)$ 与 DDPM 中的定义一致；因此可以用同一套训练好的 $\varepsilon$ 网络，只挑一个时间步子序列（例如 50、20、10、5 步）来采样。改变的是生成轨迹和采样步数，不是训练时依赖的边缘分布；更少的步数减少计算，但也要求网络在跳步时仍能给出可靠的 $x_0$ 估计，因此质量可能下降。

classifier-free guidance：训练时随机把条件 $y$ 替换成空条件 NULL（本课 10% 概率），于是同一个网络既能估计 $\varepsilon(x_t,t,y)$ 也能估计 $\varepsilon(x_t,t,\varnothing)$。采样时

$$
\tilde{\varepsilon} = \varepsilon_{\mathrm{uncond}} + w\,(\varepsilon_{\mathrm{cond}} - \varepsilon_{\mathrm{uncond}})
$$

$w=0$ 是无条件生成，$w=1$ 是纯条件，$w>1$ 是把“条件方向”放大。$w$ 越大，样本越贴合条件，但多样性下降、分布可能变尖；$w$ 太大还可能产生过饱和和失真。本课的 $w$ 取 0、2、4 做了对照。

最后，score matching 与 SDE：对加噪分布 $p_t$，score 是 $\nabla_x \log p_t(x)$；由 $x_t$ 的分布可推出 $\mathrm{score}\approx -\varepsilon_\theta/\sqrt{1-\bar{\alpha}_t}$。因此 epsilon 预测等价于估计 score，DDPM 可看作某个连续时间随机微分方程（VP-SDE）的离散化。潜空间扩散（Latent Diffusion）则是先用自编码器把图像压到低维 latent，再在 latent 上做扩散，以降低计算量；本课不涉及 latent 和 U-Net，但以上公式是它们的共同基础。

## 4. 模型结构 / 算法流程与数据流

`make_two_moons` 生成 4096 个二维点，两月标签 $y\in\{0,1\}$，噪声 0.08；`sinusoidal_embedding` 把整数时间步 $t$ 映射成 32 维 sin/cos 几何频率向量；`EpsNet` 是一个三层 MLP：输入为 [x(2维度), 时间嵌入(32), 标签嵌入(32)] 共 66 维，隐藏 128，SiLU，输出 2 维 epsilon；标签嵌入用 `nn.Embedding(3,32)`，0/1 为真实类别、2 为 NULL，参数量 25,442。`linear_beta_schedule` 返回 betas、alphas、alphas_cumprod；`q_sample` 用闭式加噪。训练循环：随机抽 batch=256，随机 $t$，抽 $\varepsilon$，算 $x_t$，随机把 10% 标签替换为 NULL，`F.mse_loss(model(x_t,t,y), noise)`，Adam 学习率 2e-3，训练 1500 步。采样：`ddpm_sample` 从标准高斯开始，按 $T-1\to 0$ 逐步算后验均值并加噪；`ddim_sample` 用 `torch.linspace(T-1,0,steps)` 选子序列，按 $\hat{x}_0$ 与 $\bar{\alpha}$ 更新；两者都调用 `epsilon_cfg` 做条件/无条件的组合。评估函数 `nearest_neighbor_metrics` 计算生成样本到真实集的平均最近邻距离、最近邻类别一致率、被生成样本命中的真实点比例，以及分两类的最近邻距离。

## 5. 训练目标与推理流程

训练日志（results.md）中 loss 从 1.1257 降到 0.2803，最后 100 步平均 0.3455，说明网络学会了在给定 $t$ 和条件下预测噪声。生成时，固定 512 个条件标签（每类 256 个）和随机种子，比较不同采样设置：DDPM-200、$w=1$ 的 nn_dist=0.0375、class_match=0.9473、coverage=0.0996；DDIM 50/20/10/5 步的 class_match 分别为 0.9629、0.9648、0.9648、0.9629，采样时间从 0.066s 降到 0.003s；CFG 方面，$w=0$ 的 class_match 只有 0.5234、nn_dist=0.0763（几乎忽略条件），$w=2$ 的 class_match=1.0000、nn_dist=0.0235，$w=4$ 的 class_match=1.0000 但 nn_dist 升到 0.0653、coverage 降到 0.0288。怎么读这些数：DDIM 减少步数能大幅省时间，但 nn_dist 更低不一定代表质量更好，可能是分布变窄或模式“塌”到少数真实点附近；coverage 上限约为 $512/4096\approx 0.125$，所以 0.10 不代表覆盖了大部分真实数据，只能用于相对比较；$w$ 从 2 增到 4 时条件一致率已饱和，但距离变差、覆盖变差，体现 guidance 的多样性代价。本课评估只是二维最近邻指标，不能替代 FID 或人工检查。

## 6. 关键设计取舍与常见误区

第一，epsilon 预测与 $x_0$ 预测不是两种模型，而是同一网络的不同参数化；关键是损失权重与训练稳定性，读论文时要看清它预测什么。第二，DDPM 的随机采样与 DDIM 的确定性采样不是“谁更高级”，而是速度-质量-多样性权衡；DDIM 的少步数依赖网络对 $x_0$ 的估计质量，步数太少会累积误差。第三，变分下界的每一项都有直觉，但实际训练常用简化损失；不要因为简化就以为它与似然无关，它是去掉权重后的一个下界变体。第四，CFG 需要训练时见过无条件分支（本课用 10% 标签丢弃），否则没有 $\varepsilon_{\mathrm{uncond}}$；$w$ 不是越大越好，要在条件一致性和多样性之间调参并用多种指标检查。第五，scale 指标要小心：coverage 的上限受生成样本数与真实集大小之比限制，不能直接当“覆盖率”解读；nn_dist 越低也可能是模式塌缩导致，必须结合可视化、分桶指标和多个 seed。第六，训练总步数 $T=200$ 与采样步数可以不同（DDIM），不要把两者混为一谈。第七，score matching、DDPM 与 SDE 是同一思想的不同连续/离散表述；潜空间扩散是把这套过程搬到自编码器的 latent 上，仍需先理解加噪与去噪目标。第八，不要一上来就抄 U-Net：先确认 $q(x_t\mid x_0)$、$\varepsilon$ 损失、后验均值和采样公式都对了，再考虑架构。

## 7. 与本课机制实验的对应

`impl/core.py` 的函数直接对应知识点：`linear_beta_schedule` 生成 $\beta$、$\alpha$、$\bar{\alpha}$；`q_sample` 是闭式前向加噪；`EpsNet` 与 `sinusoidal_embedding` 是条件噪声网络；`epsilon_cfg` 实现 CFG；`ddpm_sample` 与 `ddim_sample` 是两个采样器；`nearest_neighbor_metrics` 提供 nn_dist、class_match、coverage 等指标。`impl/run.py` 固定种子训练 1500 步，随后跑 DDPM-200、DDIM-50/20/10/5 和 $w=0/2/4$ 的引导对照，覆盖 README 要求的至少两个消融（采样步数、guidance 权重）。`impl/results.md` 给出了每组的 nn_dist、class_match、coverage 和耗时。最值得记录的失败样例是 $w=0$ 时 class_match 仅 0.5234，说明无条件分支完全忽略类别；另一个是 $w=4$ 时 coverage 掉到 0.0288、nn_dist 升到 0.0653，说明过强引导会让样本变少、变尖。若把实验迁移到真实图像，要先换掉 MLP 为 U-Net/DiT，改用图像指标（FID、人工抽查）并记录显存、延迟和采样步数，同时保持同一噪声调度、随机种子和评估协议做对照。

## 8. 自测与论文阅读提示

合上讲义回答 README 的六个问题，并手推一遍：若 $x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon$，如何从 $\varepsilon_\theta$ 得到 $\hat{x}_0$？再写出 DDPM 后验均值的两项分别来自哪里。然后读 DDPM（arXiv:2006.11239）第 3–4 节，重点看 $q(x_t\mid x_0)$ 的闭式、变分下界与简化损失；读 DDIM（arXiv:2010.02502）理解非马尔可夫前向与确定性采样；读 score matching（arXiv:1907.05600）和 Score SDE（arXiv:2011.13456）理解连续时间视角；读 CFG（arXiv:2207.12598）理解无条件训练与引导公式。有条件再看 Latent Diffusion（arXiv:2112.10752）理解潜空间扩散。自测时要能解释：为什么 $q(x_t\mid x_0)$ 可以闭式；$\varepsilon$ 与 $x_0$ 如何换算；DDIM 改变的是轨迹还是边缘；CFG 的 $w$ 如何同时影响一致性与多样性；score、SDE 与 latent diffusion 的关系。可以做两个小实验验证：把 DDPM 的噪声去掉（每步只取均值）看分布变化；把 CFG 训练中标签丢弃的比例改为 0，观察是否还能做无条件引导，从而理解 classifier-free 的含义。

## 原始论文

- **标题**：Denoising Diffusion Probabilistic Models
- **作者**：Jonathan Ho, Ajay Jain, Pieter Abbeel
- **发表**：NeurIPS 2020（2020）
- **arXiv**：[abs/2006.11239](https://arxiv.org/abs/2006.11239)
- **PDF**：[arxiv.org/pdf/2006.11239](https://arxiv.org/pdf/2006.11239)

## 扩展论文

- [Denoising Diffusion Implicit Models (2010.02502)](https://arxiv.org/abs/2010.02502)
- [Generative Modeling by Estimating Gradients of the Data Distribution (1907.05600)](https://arxiv.org/abs/1907.05600)
- [Score-Based Generative Modeling through Stochastic Differential Equations (2011.13456)](https://arxiv.org/abs/2011.13456)
- [Classifier-Free Diffusion Guidance (2207.12598)](https://arxiv.org/abs/2207.12598)
- [High-Resolution Image Synthesis with Latent Diffusion Models (2112.10752)](https://arxiv.org/abs/2112.10752)

## 官方资源

- [DDPM 官方代码（TensorFlow）](https://github.com/hojonathanho/diffusion)
- [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch)
- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)

## 学习仓库与补充资料

- [Diffusers 文档：DiffusionPipeline](https://huggingface.co/docs/diffusers/index)
- [DDIM 原论文作者代码](https://github.com/ermongroup/ddim)
- [Lilian Weng: What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)

## 读完要能回答

1. 前向加噪 q(x_t|x_0) 为什么可以闭式写成高斯？
2. DDPM 的训练目标是去噪 epsilon 还是直接预测 x_0？两者如何互相换算？
3. DDPM 的变分下界里每一项对应什么直觉？
4. DDIM 为什么可以少步数采样？它改变了边缘分布还是生成轨迹？
5. classifier-free guidance 的 w 如何影响多样性和条件一致性？
6. score matching、SDE 和潜空间扩散是什么关系？

## 机制实验（本地可跑）

在同一套 2D toy 数据（双月/棋盘）上从零实现：线性 beta schedule、q_sample、epsilon-prediction loss、DDPM 采样、DDIM 采样和 classifier-free guidance；训练一个小 MLP，比较采样步数与样本质量（分布距离/可视化），并做至少两个消融。

## 真实任务（作品集）

用 Diffusers 训练或微调一个 CIFAR-10/小图像集上的 U-Net 扩散模型（或加载小预训练模型），比较 10/50/200 步采样、有无 guidance 的 FID/人工抽查和生成时间。GPU 不够时优先完成 2D toy 和采样器对照。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：22 · 多模态对齐与偏好优化：RLHF、DPO、GRPO](../../../required/05-data-eval-align/22-multimodal-alignment/README.md) · [下一站：24 · VQ-VAE、离散 token 与自回归视觉生成 →](../24-vq-autoregressive-generation/README.md)
