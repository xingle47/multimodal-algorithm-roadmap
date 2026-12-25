# Flow Matching、Rectified Flow 与 DiT · 原始论文详解

- 标题：Flow Matching for Generative Modeling
- 作者：Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le
- 发表：ICLR 2023（2023）
- arXiv：<https://arxiv.org/abs/2210.02747>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only flow-matching-dit --papers`）

## 1. 研究背景与问题

生成模型要从简单分布（如标准高斯）采样，再学习一个变换把它推到数据分布。扩散模型把这件事拆成许多时间步：先按噪声时间表加噪，再学习每一步去噪，采样时往往需要成百上千次网络调用。连续归一化流（CNF）则把生成看成常微分方程：给定速度场 $v_t(x)$ 后，从噪声积分到数据；它可以用似然训练，但精确训练通常需要模拟 ODE，计算代价很高。论文要回答的是：能否定义一个不依赖模拟（simulation-free）的训练目标，把 CNF 当作回归问题来训练，并且不再局限于扩散过程给出的概率路径？

难点在于“边缘速度场”未知。若直接回归生成边缘分布 $p_t(x)$ 的向量场 $u_t(x)$，既采样不到 $p_t$ 下的点，也算不出 $u_t(x)$；扩散模型借助数学上可处理的加噪过程回避了这一点。论文的核心思路是：先为每个数据样本构造容易计算的条件路径 $p_t(x\mid x_1)$ 和条件速度场，再证明对这些条件目标做回归，其梯度等价于对未知边缘目标的回归。这样既保留连续时间建模和精确似然，又把训练变成简单的蒙特卡洛回归，还可以选择扩散路径之外的路径，例如最优传输（optimal transport，OT）路径。

## 2. 核心贡献

第一，论文提出 Flow Matching（FM）目标：学习参数化向量场 $v_\theta(x,t)$，使其从噪声分布积分后生成数据分布；损失直接比较 $v_\theta$ 与未知边缘速度 $u_t$。第二，针对 $u_t$ 不可计算的问题，提出条件流匹配（CFM）目标：用固定数据样本 $x_1$ 定义条件概率路径 $p_t(x\mid x_1)$，构造可解析计算的条件向量场 $u_t(x\mid x_1)$；论文证明 FM 与 CFM 对参数 $\theta$ 有相同梯度，因此优化 CFM 等价于优化 FM。第三，给出一般高斯条件路径的构造 $p_t(x\mid x_1)=\mathcal{N}(\mu_t(x_1),\sigma_t(x_1)^2 I)$ 并推导出唯一的条件速度场；该框架把 VE、VP 等扩散路径作为特例，也允许设计新的路径。第四，提出 OT 条件路径，其条件轨迹为直线且速度恒定，通常更易拟合、采样更快；作者在 CIFAR-10 和 ImageNet 多种分辨率上用相同的 U-Net 架构对比 DDPM、Score Matching、ScoreFlow，报告了更好的负对数似然、FID 和更少的函数评估次数，并展示了更快的收敛和条件超分辨率应用。论文没有提出新的网络主干，而是一个与架构无关的概率路径训练框架。

## 3. 方法与结构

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

## 4. 数据、训练与实验设置

实验使用 CIFAR-10，以及 ImageNet 的 $32\times32$、$64\times64$、$128\times128$ 分辨率做无条件生成；另有条件图像生成实验，将 ImageNet 的 $64\times64$ 图像上采样到 $256\times256$。为公平比较，作者固定 Dhariwal 与 Nichol（2021）的 U-Net 架构，尽量只改变训练目标：基线 DDPM、Score Matching、ScoreFlow 与 FM 使用相同网络和超参数，并允许基线多训练一些迭代以收敛。评价指标为负对数似然 NLL（以 bits per dimension，BPD 计）、样本质量 FID，以及自适应 ODE 求解器达到给定误差容限所需的函数评估次数 NFE（在 50k 样本上取平均）；默认用 dopri5，绝对和相对容差为 $10^{-5}$。论文还用训练过程中的 FID 曲线观察收敛，用 $2\times2$ 棋盘分布的轨迹可视化比较扩散路径与 OT 路径，并在 ImageNet 超分辨率任务中与回归基线和 SR3 比较 FID、IS、PSNR 和 SSIM。主要消融是路径类型：相同的 Flow Matching 分别配扩散路径（VP 路径）与 OT 路径。

## 5. 主要结果与证据

在相同 U-Net 条件下，FM 使用 OT 路径在 CIFAR-10 上取得 NLL 2.99 BPD、FID 6.35、NFE 142，对照 DDPM 为 3.12、7.48、274，Score Matching 为 3.16、19.94、242，ScoreFlow 为 3.09、20.78、428；在 ImageNet $32\times32$ 上，FM-OT 为 3.53 BPD、FID 5.02、NFE 122，DDPM 为 3.54、6.99、262；在 ImageNet $64\times64$ 上，FM-OT 为 3.31、14.45、138，DDPM 为 3.32、17.36、264。这组数字同时说明似然、样本质量和采样计算量三个维度上的改进，并显示只更换为 OT 条件路径也有稳定收益：CIFAR-10 上 FM 配扩散路径的 FID 为 8.06，而配 OT 路径为 6.35；ImageNet $32\times32$ 上二者分别为 6.37 和 5.02。在 ImageNet $128\times128$ 上，FM-OT 报告 NLL 2.90 BPD、FID 20.9，论文称在无条件模型中达到当时最好的 FID 之一（把使用自监督条件信息的 IC-GAN 列为例外）。

采样效率方面，论文显示 OT 路径的条件轨迹不会像扩散路径那样“越过”终点再折返，轨迹更直；在相同 NFE 下曲率更小，FID 随 NFE 的曲线更优。训练效率方面，论文报告 FM 的验证 FID 下降更快：在 ImageNet $128\times128$ 上，FM-OT 使用 500k 次迭代、batch size 1.5k、模型比对照大约 25%，而 Dhariwal 与 Nichol 的扩散模型训练 4.36m 次迭代、batch size 256；作者据此认为 FM 收敛更快，不过比较中模型、batch 和数据吞吐并不完全相同，应结合这些条件理解。条件生成方面，$64\times64$ 到 $256\times256$ 的超分辨率实验中，FM-OT 的 FID 为 3.4、IS 为 200.8，SR3 为 5.2、180.1；FM-OT 的 PSNR 24.7、SSIM 0.747 略低于 SR3 的 26.4、0.762，说明它在这里更偏向分布质量和多样性而不是逐像素保真。这些结果支持“路径设计会影响采样效率与生成质量”的论点，但实验规模主要是 CIFAR-10 和最高 $128\times128$ 的无条件图像，不能直接推断大规模文本到图像的表现。

## 6. 局限与影响

论文最值得注意的局限是：OT 路径只在条件分布层面是直的最优传输，边缘速度场由条件速度场加权平均得到，论文明确说明这并不保证边缘流是 OT 解；不同条件轨迹之间仍可能交叉、弯曲，因此高 NFE 和数值积分误差的问题并没有从根本上消失。这直接催生了后续的 rectified flow：先用当前模型生成配对，再做 reflow 使边缘路径变直。其次，论文主要构造高斯条件路径和连续数据，离散数据、非高斯路径和更一般的核函数被留作未来工作；实验也集中在 CIFAR-10/ImageNet 的像素图像和 U-Net，尚未展示大规模文本到图像或视频生成。

在推理上，FM 仍然需要数值积分，采样成本取决于向量场的学习效果和 ODE 求解器；少步数时的误差不能仅靠训练目标消除。论文的似然和 FID 比较也有边界：FID 是感知指标，不能完全反映分布覆盖；CIFAR-10 的 FID 偏高被作者归因于架构未针对该数据集优化；训练和采样计算量的比较需要结合 NFE、batch size、模型大小和训练步数一起看。

影响方面，FM/CFM 把连续生成从“设计扩散过程”转为“设计概率路径 + 回归条件向量场”，使训练可以 simulation-free 地扩展到高维，也让非扩散路径成为合法选择。后续的 rectified flow 直接采用了这一条件流匹配视角，通过 reflow 实现少步生成；SD3 等文生图模型采用 rectified flow 训练；DiT 则把生成主干换成 Transformer 并使用 adaLN-Zero 处理时间条件，是标题中另一条后续线索（并非本文提出）。此外，扩散模型中的 VP/VE 路径被本文统一为特例，这也改变了研究者理解和比较扩散目标的方式。

## 7. 阅读路线与思考题

阅读时先抓住第 2、3 节的三条主线：边缘流与条件流的关系（定理 1）、FM 与 CFM 梯度相同（定理 2）、以及高斯路径的闭式速度（定理 3）。然后再看第 6 节的表 1 和图 5，比较 OT 与扩散路径在 NFE、FID 和训练曲线上的差异；附录 A 的证明和附录 E 的训练细节可用来核对公式与实现。读完本文，建议接着读《Flow Straight and Fast》（rectified flow）理解 reflow，再读 DiT 的 adaLN-Zero、patchify 与时间条件设计，最后对照 SD3 等使用 rectified flow 的大规模模型；课程 README 的“扩展论文”和“官方资源”中列出的官方实现和延伸资料也可用于对照。

课堂实验层面，先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`，但要注意 `impl/` 是 2D 双月和小图机制实验，不能把其中的 toy 指标当作论文的 FID/NLL；标题中提到的 Rectified Flow 与 DiT 也是后续延伸，不是本文的实验内容。思考题：为什么说 CFM 的条件路径是直线，不代表边缘路径也是直线？请写出 VP 路径和 OT 路径的 $\mu_t,\sigma_t$ 并比较它们的 $u_t$；为什么 OT 路径在少步数下更有优势？FM 与 DDPM 的训练目标和采样方式分别差在哪里？如果数据是离散 token，需要改动公式中的哪些部分？阅读时还要注意：论文报告的是相同 U-Net 下的受控比较，哪些结论可以推广到更大模型和文生图，哪些还需要额外证据？
