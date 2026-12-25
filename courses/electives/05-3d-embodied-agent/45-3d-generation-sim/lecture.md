# 45 · 3D 生成与具身仿真 知识点与原理讲解

## 1. 这课解决什么问题

3D 生成要回答的是：能否从一段文字、一张图或少量视图出发，得到一个能任意换视角渲染、能编辑、能放进仿真器的三维资产。与二维图像不同，三维世界没有固定的像素网格，必须选择一种表示：网格（mesh）、点云（point cloud）、体素、神经辐射场（NeRF）或 3D 高斯泼溅（3D Gaussian Splatting，3DGS）。每种表示在可微渲染、几何精度、内存、编辑和物理仿真接口上都有不同取舍。

更大的困难是数据：高质量、带文本标注的三维资产远少于图像-文本对，直接在三维数据上训练扩散模型也缺少成熟的架构。DreamFusion 给出的路线是“从二维蒸馏三维”：冻结一个在海量图像-文本对上训练好的文生图扩散模型（论文使用 Imagen），把它当作图像空间上的概率密度先验，通过 Score Distillation Sampling（SDS）把 2D 先验的打分方向反传到 NeRF 参数上。整个过程不需要三维训练数据，也不需要修改扩散模型。

本课还把这套方法放进具身仿真的语境：三维资产是仿真环境的内容来源，而具身智能关心的是场景与物体在物理世界中如何被感知、操纵和迁移。sim-to-real（仿真到真实）要求的不只是“看起来像”，还包括接触、摩擦、质量、传感器延迟等物理与感知差异。本课先把 3D 表示、text-to-3D 与 SDS 讲清楚，再讨论这些资产如何服务仿真以及为什么仿真中表现好的策略未必能直接迁移到真实机器人。

## 2. 前置知识

第一是三维视觉基础：针孔相机模型、内参和外参、射线生成、透视投影，以及 NeRF 的体渲染公式。需要能说清相机坐标系与世界坐标系的区别，知道一条射线由相机原点和方向定义，渲染图像是把三维场沿射线积分或采样的结果。

第二是扩散模型：前向加噪过程、噪声预测网络 $\epsilon_\phi$、去噪目标、score 与噪声的关系，以及 classifier-free guidance（CFG）。如果已经修过 `diffusion-models` 和 `3d-vision`，这里正好把两条知识线接起来：扩散模型在图像空间给出“往哪个方向更像目标分布”，3D 视觉提供“如何把三维参数可微地映射成图像”。

第三是 PyTorch 自动微分：要理解 $\partial x/\partial\theta$ 是渲染器对三维参数的雅可比，理解 `detach()` 会把一项从计算图中截断。还要熟悉张量形状、广播、`torch.cdist`、`torch.einsum` 和 Adam 优化器。最后，具身仿真部分需要一点强化学习和机器人仿真背景：状态、动作、奖励、策略，以及域随机化（domain randomization）和 sim-to-real gap 的基本概念。

## 3. 核心概念与公式

**三维表示。** 点云是 $N$ 个三维点 $\{\mathbf{p}_i\in\mathbb{R}^3\}_{i=1}^{N}$，可带颜色或特征；网格由顶点 $\mathbf{V}\in\mathbb{R}^{N_v\times3}$ 与面片 $\mathbf{F}$ 组成；体素是规则三维网格上的占据或密度；NeRF 把场景写成连续函数 $F_\Theta:(\mathbf{x},\mathbf{d})\mapsto(\mathbf{c},\sigma)$，其中 $\mathbf{x}$ 是三维位置，$\mathbf{d}$ 是观察方向，$\mathbf{c}$ 是颜色，$\sigma$ 是体积密度。3DGS 则用一组带均值 $\mu_i$ 和协方差 $\Sigma_i$ 的各向异性高斯表示场景：

$$
G_i(\mathbf{x})=\exp\left(-\frac{1}{2}(\mathbf{x}-\mu_i)^{\top}\Sigma_i^{-1}(\mathbf{x}-\mu_i)\right).
$$

**体渲染。** 对一条从相机出发的射线 $\mathbf{r}(t)=\mathbf{o}+t\mathbf{d}$，NeRF 的颜色是沿射线积分：

$$
\hat C(\mathbf{r})=\int_{t_n}^{t_f}T(t)\,\sigma(t)\,\mathbf{c}(t)\,dt,
\qquad
T(t)=\exp\left(-\int_{t_n}^{t}\sigma(s)\,ds\right),
$$

离散实现写成

$$
\hat C(\mathbf{r})=\sum_{i=1}^{N_s}T_i\,\alpha_i\,\mathbf{c}_i,
\qquad
\alpha_i=1-e^{-\sigma_i\delta_i},
\qquad
T_i=\prod_{j<i}(1-\alpha_j),
$$

其中 $\delta_i$ 是相邻采样点间距。这个求和让渲染对 $\Theta$ 可微，是 DreamFusion 能把图像空间梯度传回三维参数的前提；3DGS 使用类似的 alpha 混合，只是把连续的辐射场替换成显式高斯。

**扩散模型与分数。** 给定干净图像 $x_0$，前向过程在随机时间步 $t$ 加入高斯噪声：

$$
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,\mathbf{I}),
$$

其中 $\bar\alpha_t=\prod_{s\le t}\alpha_s$。去噪网络用

$$
\mathcal{L}_{\mathrm{Diff}}=\mathbb{E}_{x_0,t,\epsilon}\left[\left\|\epsilon_\phi(x_t,t,y)-\epsilon\right\|_2^2\right]
$$

训练，$y$ 是文本条件。训练好的网络近似数据分布的 score：

$$
\nabla_{x_t}\log p_t(x_t)\approx-\frac{\epsilon_\phi(x_t,t,y)}{\sqrt{1-\bar\alpha_t}}.
$$

因此“噪声预测误差”不仅是一个回归误差，它指向图像空间里概率密度更高的方向。

**Score Distillation Sampling。** DreamFusion 把待优化的三维参数记为 $\theta$，把可微渲染器记为 $x=g(\theta)$。它不直接最小化 $\mathcal{L}_{\mathrm{Diff}}$，而是对渲染图加噪后让冻结扩散模型预测噪声，再把这个残差当作渲染图上的更新方向。SDS 梯度为

$$
\nabla_\theta\mathcal{L}_{\mathrm{SDS}}
=\mathbb{E}_{t,\epsilon}\left[
w(t)\left(\hat\epsilon_\phi(x_t;y,t)-\epsilon\right)
\frac{\partial x}{\partial\theta}
\right],
$$

其中 $x_t=\sqrt{\bar\alpha_t}x+\sqrt{1-\bar\alpha_t}\epsilon$。实际实现中把 $\hat\epsilon_\phi-\epsilon$ 用 `detach()` 当常数，只对 $x$ 求导，所以无需通过扩散模型的 U-Net 反传。$w(t)$ 是与噪声水平相关的权重；论文用 CFG 强化文本条件：

$$
\hat\epsilon_\phi(x_t;y,t)
=(1+\omega)\,\epsilon_\phi(x_t;y,t)-\omega\,\epsilon_\phi(x_t;\varnothing,t),
$$

$\varnothing$ 表示空文本条件，$\omega$ 是引导强度。DreamFusion 使用较大的 $\omega$，并发现这能让生成更贴合文本，但也会放大伪影。

**多视角一致性与 3D 资产。** 优化时从随机相机 $c$ 渲染 $x^{(c)}=g(\theta,c)$。所有视角共享同一个 $\theta$，所以 2D 先验必须通过这个共享参数达成一致；这正是 DreamFusion 能从 2D 先验“长出”三维结构的关键。但它没有显式的多视角一致性损失，先验本身也不真正知道三维几何，因此会出现 Janus 问题（同一物体上反复出现“正面脸”或正面向前的纹理）。把 NeRF 导出为网格需要 marching cubes 一类的等值面提取，再做纹理或光照烘焙；3DGS 则天然是显式高斯基元，适合实时渲染，但文件更大、初始化更敏感。

**具身仿真与 sim-to-real。** 仿真器中的三维资产要参与碰撞、接触、抓取等物理过程。策略在仿真里训练后部署到真实世界，会面对渲染外观、摩擦系数、质量、传感器噪声、执行器延迟等差异。常见做法是域随机化：在仿真中随机化纹理、光照、质量、摩擦和相机参数，让策略更鲁棒；更严格的方法还包括系统辨识、real-to-sim 重建和在线自适应。3D 生成能降低搭建仿真环境的资产成本，但“生成得好看”不等于“物理可用”。

## 4. 模型结构 / 算法流程与数据流

DreamFusion 由两个网络组成。第一个是冻结的 2D 文生图扩散模型（Imagen），它接收带噪图像、时间步和文本条件，输出噪声预测 $\hat\epsilon_\phi$；它的参数不更新。第二个是待优化的 NeRF，论文基于 mip-NeRF 360 的变体，输出密度与反照率（albedo），并在随机光照下做可微渲染。训练时流程如下：

1. 采一段文本提示 $y$，编码成条件向量；
2. 随机采相机 $c$（方位、俯仰、视场等），从 NeRF 渲染一张 $H\times W$ 图像 $x$；
3. 随机采时间步 $t$ 与噪声 $\epsilon$，得到 $x_t$；
4. 把 $x_t$、$t$、$y$ 送入冻结的 Imagen，得到 $\hat\epsilon_\phi$；
5. 用 CFG 组合条件与无条件预测，计算 $\hat\epsilon_\phi-\epsilon$，停止其对参数的梯度；
6. 通过可微渲染器计算 $\partial x/\partial\theta$，用 SDS 梯度更新 NeRF；
7. 重复上万次；训练完可渲染新视角、重打光，或提取网格。

张量形状上，渲染图 $x$ 是 $(3,H,W)$，加噪后 $x_t$ 同形，扩散模型输出同形；反向传播只穿过渲染器，不穿过 U-Net。论文在随机视角之外还做了几件事：按相机位置在提示词后追加 “front view”“side view”“back view”“top view”等视角描述（view-dependent prompting）；同时优化带光照的渲染和不受光照的 albedo 渲染；用无纹理的着色几何图（textureless）作为额外监督；并对密度、法线和不透明度加正则，限制场景在固定包围球内，防止 NeRF 用贴片或漂浮物“骗过”2D 先验。这些设计在消融中都被证明对几何质量有帮助。

本课的 toy 把 NeRF 换成点云，把神经扩散先验换成由训练视角图像构成的 GMM 先验。数据流是：点云 $(N,3)$ 经过相机旋转得到 $(N,3)$，取前两维投影到像素网格，用高斯核 splat 成 $(V,3,H,W)$ 渲染图，再归一化到 $[-1,1]$；GMM 先验保存 $K$ 个展平图像均值，形状 $(K,3HW)$。SDS 时，取一批渲染图 $x$，随机采 $t$ 加噪，用 GMM 的闭式去噪器得到 $\hat\epsilon$，计算代理损失并反传到点云。点云颜色由 `sigmoid(points)` 决定，因此梯度既能改几何，也能改外观；评估另用一部分未参与训练和先验的视角。

## 5. 训练目标与推理流程

DreamFusion 的“训练”严格说是**逐个提示词的三维优化**，不是训练一个通用的 text-to-3D 网络：扩散模型完全冻结，只优化 NeRF 参数 $\theta$；换一段提示词就要重新优化一遍。目标不是让 $\|\hat\epsilon-\epsilon\|^2$ 最小，而是让 SDS 梯度推动渲染图走向冻结扩散模型认为高密度的图像区域。论文附录把 SDS 解释为一种加权概率密度蒸馏：在某个噪声水平下，最小化渲染图诱导的分布与扩散模型学习到的分布之间的 KL 散度，其梯度会包含扩散模型雅可比；去掉该雅可比后得到实现中的实用梯度。因此 SDS 不是严格的似然最大化，梯度有偏、方差大，需要靠随机时间步、CFG、视角增广和正则化稳定训练。

训练完成后，推理就是：用训练好的 NeRF 渲染任意相机视角；用 Lambertian 光照模型重新打光；用 marching cubes 提取网格并导出，放进 3D 工具或渲染器。没有新网络、没有摊销（amortized）生成，单场景优化成本较高，但好处是无需 3D 数据、能直接复用现成的 2D 生成模型。

本课 toy 把两种目标放在一起比较。直接监督基线最小化目标视角上的图像 MSE：

$$
\mathcal{L}_{\mathrm{direct}}=\left\|g(\theta,c)-x^{\star}(c)\right\|_2^2,
$$

它拥有目标图像的真实像素，梯度精确但需要目标视图。SDS 分支不比较像素，只把渲染图加噪后送进 2D 先验，读取“噪声残差指向哪里”。先验的 GMM 由 48 张训练视角图构成，去噪器是闭式的，因而不需要训练神经扩散网络。最后在 12 个与训练和先验都不同的评估视角上计算图像 MSE、PSNR，并计算点云到目标椭球点云的对称 Chamfer 距离；前者衡量多视角成像相似度，后者衡量几何误差。

## 6. 关键设计取舍与常见误区

**表示取舍。** 网格适合编辑和物理引擎，但可微渲染与拓扑变化困难；点云简单、可微、易加 SDS，但缺少表面和体积，容易有孔洞；NeRF 图像质量高、支持体渲染和重打光，但渲染慢、内存和训练成本高；3DGS 渲染快、显式、易与光栅化结合，但高斯基元数量大、初始化与致密化策略敏感，几何提取不如 NeRF/mesh 直接。DreamFusion 选择 NeRF，是因为当时它提供了成熟的可微渲染与几何正则化工具；后续 Magic3D、ProlificDreamer 和 3DGS 时代的 text-to-3D 工作都在重做这个取舍。

**SDS 的常见误区。** 第一，SDS 不是“把渲染图和扩散模型生成的图做 MSE”。它是一个 score 方向的估计，且实现中必须把 $\hat\epsilon-\epsilon$ 停止梯度；如果误把 U-Net 反传，计算量和显存都会爆炸，梯度性质也改变。第二，CFG 权重不是越大越好：增大 $\omega$ 能增强文本对齐，但会放大饱和、过锐和伪影；论文使用较大权重是为了在 2D 先验上获得足够强的条件信号。第三，SDS 没有显式三维一致性约束，Janus 问题来自 2D 先验的“正面偏见”和多视角之间缺少协调；view-dependent prompting 只是缓解，不是根治。第四，渲染图看起来“像”不代表几何正确：CLIP R-Precision 是单视角 2D 指标，平坦的几何加上贴图也能得高分，所以论文特意加入无纹理渲染评估和消融。第五，toy 里的 GMM 先验来自目标物体的训练视角，因此它非常“强”但也很“窄”，不是文本条件先验，不能把 toy 指标当成 paper 的生成质量。

**sim-to-real 的取舍。** 仿真资产的外观真实不等于物理真实；抓取、接触和形变任务对摩擦、质量、柔性、传感器噪声很敏感。域随机化能覆盖训练分布内的变化，但无法保证覆盖真实世界的长尾；如果仿真渲染和真实相机差别很大，视觉策略会出现“仿真里很好、真机上失效”。因此评估具身策略时，要分别报告仿真内指标、跨域指标和真实机器人指标，不能只看仿真成功率。3D 生成的资产若要做仿真，还需要保证水密性、正确的尺度、碰撞体与物理参数，而不是只导出视觉网格。

## 7. 与本课机制实验的对应

实验入口是 `impl/run.py`，核心实现位于 `impl/core.py`。`fibonacci_sphere` 生成初始球面与目标椭球，`view_rotation` 和 `make_pixel_grid` 定义相机与像素坐标，`render_pointcloud`/`render_views` 把点云可微地投影、加高斯核并聚合成 $(V,3,H,W)$ 图像，`chamfer_distance` 计算几何误差。`make_schedule` 构造 $\bar\alpha_t$；`gmm_denoiser` 是 GMM 先验的闭式噪声预测器；`sds_surrogate` 取出加噪渲染图上的残差并按 SDS 形式构造代理损失。整个流程只用点云 384 个可学习参数、48 个 $3\times24\times24$ 的先验模态，不下载任何数据或权重。

实际运行中，初始单位球到目标椭球的 Chamfer 距离为 $0.3733$。直接图像监督把评估视角 MSE 从 $0.01614$ 降到 $0.00159$（PSNR 27.99 dB），Chamfer 降到 $0.0723$；SDS 把 MSE 降到 $0.01008$（PSNR 19.96 dB），Chamfer 降到 $0.3274$（CPU 复跑数值略有差异，见 `impl/results.md`）。这验证了两件事：可微渲染与反传链路可用；SDS 确实能在不直接比较目标像素的情况下改善几何和图像。但 SDS 明显弱于直接监督，原因包括先验只有 48 个离散视角、没有文本条件和 CFG、没有 3D 正则、优化步数少，以及点云表示本身缺少表面约束。这个实验是 SDS 的机制演示，不是 DreamFusion 的复现，也不使用任何真实文本-3D 模型。

## 8. 自测与论文阅读提示

合上讲义后，先回答：SDS 梯度里为什么可以省掉 U-Net 的雅可比？把 $\hat\epsilon-\epsilon$ 停止梯度到底改变了什么？CFG 的 $\omega$ 过大和过小分别会怎样？NeRF、点云、网格、3DGS 在渲染速度、几何提取、显存和仿真接口上如何取舍？Janus 问题是如何产生的，view-dependent prompting 为什么只能缓解？为什么论文用无纹理渲染评估几何，而不能只看 CLIP R-Precision？sim-to-real 中“视觉真实”和“物理真实”为什么不是一回事？

阅读路线建议：先复习 NeRF（Mildenhall 等，2020）的体渲染公式和 DDPM（Ho 等，2020）的加噪/去噪推导，再读 CFG 与 Imagen 的文本条件机制；然后集中读 DreamFusion 论文第 3–5 节，尤其是 SDS 梯度的推导、NeRF 场景结构和消融实验，附录中关于概率密度蒸馏的部分可以帮助理解 SDS 与 KL 散度的联系。之后对照 Dream Fields（Jain 等，2022）理解“CLIP 引导”和“扩散先验”的差别，再读 Magic3D、ProlificDreamer 以及 3DGS 系列的 text-to-3D 工作，观察它们如何解决速度、分辨率、过饱和和 Janus 问题。最后回到具身仿真：把生成资产放进物理引擎时，思考哪些几何、尺度和物理属性必须被显式验证，以及域随机化、系统辨识和 real-to-sim 能否弥补 sim-to-real gap。读完应能自己写出 SDS 的完整梯度公式，并解释为什么它是“从 2D 蒸馏 3D”的核心接口，而不是简单的图像重建损失。
