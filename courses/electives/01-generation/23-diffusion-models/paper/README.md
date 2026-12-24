# 扩散模型基础：DDPM/DDIM、Score 与 Guidance · 原始论文详解

- 标题：Denoising Diffusion Probabilistic Models
- 作者：Jonathan Ho, Ajay Jain, Pieter Abbeel
- 发表：NeurIPS 2020（2020）
- arXiv：<https://arxiv.org/abs/2006.11239>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only diffusion-models --papers`）

## 1. 研究背景与问题

2020 年前后，图像生成的主流是 GAN、VAE 和自回归模型。GAN 样本锐利但训练不稳定、易模式崩塌；VAE 训练稳定但样本偏模糊；自回归模型似然好但采样慢。扩散模型把生成过程定义为一个逐步加噪再逐步去噪的马尔可夫链，形式上属于隐变量模型，理论上可以借变分下界训练、给出似然，但此前的工作要么样本质量不突出，要么推导复杂、难以落地。

DDPM 的问题正是：能否把“去噪扩散”做成一个简单、可训练、样本质量高的生成模型？具体包括：前向加噪是否能用闭式高斯写出、反向过程如何参数化、变分下界如何化简成可操作的损失、是否会出现与其他隐变量模型一样的后验崩塌、以及如何设计去噪网络架构才能得到有竞争力的 FID 与似然。论文给出了完整答案，并让它成为后续扩散模型的通用基础。

## 2. 核心贡献

第一，把扩散概率模型表述为一条固定的前向加噪马尔可夫链和一个可学习的反向去噪链，并给出完整的变分下界训练目标。第二，推导出前向分布 $q(x_t\mid x_0)$ 的闭式高斯形式与反向过程的闭式后验，使训练目标可以化简为逐时间步的噪声预测回归。第三，提出简化损失 $L_{\mathrm{simple}}$：不去逐时间步加权、直接最小化预测噪声与真实噪声的平方误差，并发现它在样本质量上优于完整变分下界；同时指出预测噪声（$\varepsilon$）比直接预测 $x_0$ 更有效。第四，设计并验证了适合去噪的 U-Net 架构（时间步的正弦嵌入注入、组归一化、自注意力等）。第五，在 CIFAR-10 与 LSUN 等无条件生成数据集上报告有竞争力的 FID，并在无损压缩（bits-per-dim）上展示扩散模型作为似然模型的潜力。这篇论文成为后续 DDIM、Score SDE、条件扩散与引导方法的共同出发点。

## 3. 方法与结构

前向过程是一串高斯转移。给定预设的方差调度 $\beta_1,\dots,\beta_T$（论文取 $T=1000$，线性从 $\beta_1=10^{-4}$ 到 $\beta_T=0.02$），记 $\alpha_t=1-\beta_t$、$\bar{\alpha}_t=\prod_{s=1}^{t}\alpha_s$，有

$$
q(x_t\mid x_{t-1})=\mathcal{N}\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right)
$$

由于每一步都是线性高斯变换，多个独立高斯之和仍是高斯，因此可以从 $x_0$ 直接采样任意时间步：

$$
q(x_t\mid x_0)=\mathcal{N}\left(x_t;\sqrt{\bar{\alpha}_t}\,x_0,\ (1-\bar{\alpha}_t)I\right),\qquad x_t=\sqrt{\bar{\alpha}_t}\,x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon
$$

反向过程参数化为一个由网络预测均值的高斯

$$
p_\theta(x_{t-1}\mid x_t)=\mathcal{N}\left(x_{t-1};\mu_\theta(x_t,t),\ \sigma_t^2 I\right)
$$

其中 $\sigma_t^2$ 可以固定为 $\beta_t$ 或 $\tilde{\beta}_t=\beta_t(1-\bar{\alpha}_{t-1})/(1-\bar{\alpha}_t)$，论文发现固定方差已经足够。时间步 $t$ 的对数似然通过变分下界分解为 KL 与重建项：

$$
\mathcal{L}_{\mathrm{vlb}}=\mathbb{E}_q\left[-\log p_\theta(x_0\mid x_1)+\sum_{t>1}D_{\mathrm{KL}}\left(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\right)\right]
$$

后验 $q(x_{t-1}\mid x_t,x_0)$ 也是闭式高斯，重参数化后每一项都能写成预测噪声与真实噪声的加权均方误差。论文进一步提出简化目标

$$
\mathcal{L}_{\mathrm{simple}}=\mathbb{E}_{t,x_0,\varepsilon}\left[\left\|\varepsilon-\varepsilon_\theta\left(\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\,\varepsilon,\ t\right)\right\|^2\right]
$$

它其实是用 $t$ 的一致采样替换掉逐时间步的权重，再丢掉与 $\theta$ 无关的常数。对应的后验均值写成

$$
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\varepsilon_\theta(x_t,t)\right)
$$

采样时从 $x_T\sim\mathcal{N}(0,I)$ 出发，按 $t=T,\dots,1$ 逐步用上面公式得到 $x_{t-1}$，并在 $t>1$ 时按 $\sigma_t$ 加一点高斯噪声；$t=1$ 时不再加噪，得到最终样本。网络 $\varepsilon_\theta$ 是一个 U-Net：残差块中注入时间步的正弦嵌入，使用组归一化，在较低分辨率特征图上加自注意力，输入带噪声的 $x_t$。

从 score matching 的角度看，$\varepsilon_\theta(x_t,t)$ 与 $\nabla_{x_t}\log p_t(x_t)$ 成正比（符号与尺度由 $\sqrt{1-\bar{\alpha}_t}$ 决定），因此“预测噪声”等价于“估计得分”，DDPM 也成为连续时间 score-based 扩散模型的离散化版本。

## 4. 数据、训练与实验设置

实验以无条件生成任务为主：CIFAR-10（$32\times32$）与 LSUN $256\times256$ 的卧室、教堂等类别。训练时每步均匀采样 $t\in\{1,\dots,T\}$、从数据集中取 $x_0$、采样 $\varepsilon\sim\mathcal{N}(0,I)$，用上面的闭式公式构造 $x_t$，最小化 $L_{\mathrm{simple}}$；使用 Adam 优化器、固定的学习率（约 $2\times10^{-4}$）、权重指数移动平均（EMA）用于采样；架构采用带时间嵌入的 U-Net，注意力只放在部分分辨率层。

评测采用 FID（Frechet Inception Distance）衡量样本分布距离，并在 CIFAR-10 上报告 Inception Score 与比特/维度（bits-per-dim）的无损压缩数值；与 PixelCNN++、GAN、VAE 等基线对比。消融围绕三件事：预测目标选 $\varepsilon$ 还是 $x_0$（或二者的组合）、训练目标用完整的 $\mathcal{L}_{\mathrm{vlb}}$ 还是 $\mathcal{L}_{\mathrm{simple}}$、反向方差用固定 $\beta_t$ 或学习到的 $\sigma_t$。论文还报告采样过程可做渐进式（progressive）编码/解码，即先生成低噪声时间步的近似再逐步细化，用于压缩与生成分析。

## 5. 主要结果与证据

主要结果：在 CIFAR-10 的无条件生成上，DDPM 报告 FID 约 3.17、Inception Score 约 9.46，在当时的无条件生成模型中具有竞争力；在 LSUN $256\times256$ 等数据集上也取得与当时最优方法可比的 FID，且样本质量在人工与自动指标上都表现良好。作为似然模型，论文也报告了 CIFAR-10 上的 bits-per-dim，并与渐进式无损压缩实验结合，说明变分下界训练在生成之外还能给出可用的似然估计。

消融证据：第一，预测 $\varepsilon$ 的目标优于直接预测 $x_0$；第二，使用简化的 $L_{\mathrm{simple}}$ 并移除逐时间步权重后，FID 更好，说明“样本质量”与“严格似然”之间存在权衡，简化损失虽然不再是精确的变分下界，却更适合训练；第三，反向方差取固定值（$\beta_t$ 或 $\tilde{\beta}_t$）就能得到好结果，不需要学习 $\sigma_t$；第四，EMA 与 U-Net 中的时间嵌入、组归一化、自注意力等架构选择对质量有明显影响。论文还指出采样质量随 $T$ 和噪声调度变化，训练过程较稳定、没有出现明显的后验崩塌。

需要说明，这些数字来自论文的实验设置（CIFAR-10 与 LSUN 尺寸、特定 U-Net 与调度），不应直接搬到你自己的数据上；论文的推理需要走 $T$ 步，采样成本较高，这也是后续 DDIM 等加速方法要解决的问题。

## 6. 局限与影响

局限方面：其一，采样慢，生成一张图需要约 $T=1000$ 次网络前向，成本远高于 GAN 的一步生成；其二，本论文只做无条件生成（以及按类别像素级条件），没有文本/指令条件、也没有 classifier guidance 等引导机制，条件生成与可控性要由后续工作补充；其三，训练与推理都依赖大量算力，U-Net 架构与噪声调度的选择需要经验；其四，FID/IS 等指标本身有争议，且与当时最强的自回归模型相比，扩散模型的似然数值并非其强项，扩散模型的优势主要在样本质量与训练稳定性；其五，样本多样性、模式覆盖与长训练稳定性仍需后续评估；其六，固定方差、线性调度等选择是在论文的实验范围内验证的，换数据与分辨率未必最优。

影响方面：DDPM 奠定了扩散模型的标准配方——前向噪声调度、$\varepsilon$ 预测、简化损失、时间嵌入 U-Net——并启发了一系列改进：DDIM 与各类快速采样器、Score SDE 的连续时间视角、classifier guidance 与 classifier-free guidance、latent diffusion（在自编码器隐空间做扩散）、以及今天的 DiT/视频扩散与多模态生成模型。它让“扩散”成为图像、视频乃至离散生成的通用底座，也使似然、样本质量与采样效率之间的权衡成为该领域的核心议题。

## 7. 阅读路线与思考题

建议阅读顺序：先读引言里对扩散思想与 GAN/VAE 定位的讨论，再读第 2 节前向与反向过程的定义及第 3 节变分下界与 $\mathcal{L}_{\mathrm{simple}}$ 的推导（附录的 KL 展开建议对照），然后读第 4 节架构与算法表，最后看第 5 节的 FID、bits-per-dim 与消融。可以自己用两页纸重推 $q(x_t\mid x_0)$ 的闭式和后验 $q(x_{t-1}\mid x_t,x_0)$。

思考题：为什么 $q(x_t\mid x_0)$ 有闭式高斯形式？变分下界中每一项对应什么直觉，为什么简化损失反而更好？预测 $\varepsilon$ 与预测 $x_0$ 如何互相换算，各自适合什么场景？固定方差为什么足够，学习方差会带来什么？DDPM 采样为何是 $T$ 步的，可以用什么方法加速？score、SDE 与 DDPM 的关系是什么？后续的 classifier-free guidance 是怎样在 DDPM 基础上加入条件并放大条件信号的？

先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`。扩展论文、官方代码和更多资料见课程 README 的“扩展论文”和“官方资源”。
