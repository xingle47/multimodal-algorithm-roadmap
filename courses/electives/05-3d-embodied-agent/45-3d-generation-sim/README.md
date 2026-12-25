# 45 · 3D 生成与具身仿真

> E · 3D、具身与 Agent（选修）　｜　选修　｜　主论文：**DreamFusion: Text-to-3D using 2D Diffusion**

> **提示**：本课 impl 是机制实验，不是 DreamFusion 复现；toy SDS 的 GMM 先验由目标训练视角图像构成，没有文本条件和 3D 监督，指标不能与论文结果比较。

## 先修

44 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM、26 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance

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

把冻结的 2D 文生图扩散模型当作 3D 先验，用 Score Distillation Sampling（SDS）把图像空间梯度反传到 NeRF；无需三维训练数据，是 text-to-3D、3D 资产生成以及仿真内容构建的重要范式起点。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：DreamFusion: Text-to-3D using 2D Diffusion
- 作者：Ben Poole 等
- 发表：ICLR 2023（2023）
- arXiv：<https://arxiv.org/abs/2209.14988>
- 本地英文原文：尚未下载（PDF 不提交到 Git）

### 1. 研究背景与问题

2022 年前后，文本到图像的扩散模型在数十亿图文对上训练后，已经能根据文本提示生成细节丰富的图像。把这条路复制到三维，会遇到两个现实障碍。第一，缺少规模足够大、带有文本标注的三维资产数据，也没有像图像 U-Net 那样成熟的三维去噪架构。第二，三维没有统一的像素网格：网格、点云、体素和神经辐射场（NeRF）在可微性、渲染速度和内存上差异很大，如何把“生成”接到这些表示上仍然开放。

在 DreamFusion 之前，已有工作用 CLIP 这类图文判别模型作为损失来优化三维表示，例如 Dream Fields 和 CLIP-Mesh。它们证明“从 2D 指导 3D”是可行的，但 CLIP 是一个判别式的相似度分数，不是图像分布的概率密度；不断最大化 CLIP 分数容易被对抗性纹理或二维贴片“钻空子”，出现过饱和、几何扁平、只从特定视角看起来好等问题。另一类思路是直接在三维数据上训练扩散模型，但受限于数据规模和架构，难以达到 2D 扩散模型的生成质量。

DreamFusion 的问题因此是：能否把一个已经训练好的 2D 文生图扩散模型当作冻结的**概率密度先验**，在不引入任何三维训练数据、也不修改扩散模型的前提下，优化出一个可从任意视角观察的三维场景？作者选择 NeRF 作为三维表示，因为 NeRF 的体渲染可以对相机参数和场景参数求导；又选择 Imagen 作为 2D 引导模型，因为它在大规模图文上训练，能够对文本条件给出可靠的去噪方向。论文由 Google Research 与 UC Berkeley 的 Ben Poole、Ajay Jain、Jonathan T. Barron 和 Ben Mildenhall 完成，先以 arXiv 预印本形式发表于 2022 年 9 月，后发表于 ICLR 2023。

### 2. 核心贡献

第一，论文提出 Score Distillation Sampling（SDS）。给定一个可微的参数化生成器 $x=g(\theta)$（这里 $\theta$ 是 NeRF 参数，$x$ 是渲染图），SDS 用冻结扩散模型的噪声预测残差构造更新方向，而不需要把梯度穿过扩散模型的 U-Net。其核心观察是：对标准扩散损失求导时会得到一项包含 U-Net 雅可比的项，但把扩散模型视作先验时，这一项既昂贵又不稳定，省略它反而能产生有效的优化梯度。论文在附录中进一步把 SDS 解释为一种加权概率密度蒸馏的梯度，使其不只是“启发式技巧”。

第二，DreamFusion 给出了完整的 text-to-3D 系统：输入文本提示，随机采相机，从 NeRF 渲染图像，加噪后交给冻结的 Imagen，用 SDS 更新 NeRF；训练完成后可渲染新视角、重新打光，并用 marching cubes 把 NeRF 导出为网格。整个过程不使用三维训练数据，也不微调图像扩散模型。

第三，论文系统分析了“怎样让 2D 先验更懂三维”。它加入随机视角范围（ViewAug）、按相机位置在提示词后追加 front/side/back/top view 等方向描述（ViewDep）、同时优化带光照渲染与无光照 albedo 渲染（Lighting）、以及用无纹理的着色几何图做额外约束（Textureless）。此外还有固定包围球、密度/法线/不透明度正则等工程手段，避免 NeRF 用相机前的漂浮密度或二维贴片骗过 2D 打分器。

第四，论文建立了评测流程：使用 Dream Fields 的 153 条物体中心 COCO 验证提示，以 CLIP R-Precision 在颜色渲染、albedo 渲染和无纹理渲染上评估，并进行人类偏好研究；对比 Dream Fields、CLIP-Mesh，以及在相同三维表示下重新实现并增强的 Dream Fields。消融实验显示上述视角、提示、光照和无纹理设计会逐步改善几何质量。

第五，论文展示了大量定性结果和可交互的 3D 资产库，并说明生成结果可以重新打光、导出网格、组合进场景。它为后续 text-to-3D 研究提供了统一的“2D 先验 + 可微 3D 表示 + SDS”范式，也把概率密度蒸馏与三维生成联系起来。

### 3. 方法与结构

**从扩散损失到 SDS。** 记 2D 扩散模型为 $\epsilon_\phi$，给定干净图像 $x$ 与时间步 $t$，加噪图像为

$$
x_t=\sqrt{\bar\alpha_t}\,x+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,\mathbf{I}).
$$

标准扩散训练最小化 $\|\epsilon_\phi(x_t;y,t)-\epsilon\|_2^2$。如果直接把它当损失对 $\theta$ 求导，梯度中会同时出现“噪声预测误差”和“穿过 U-Net 的雅可比”两部分。DreamFusion 定义

$$
\nabla_\theta\mathcal{L}_{\mathrm{SDS}}
=\mathbb{E}_{t,\epsilon}\left[
w(t)\left(\hat\epsilon_\phi(x_t;y,t)-\epsilon\right)
\frac{\partial x}{\partial\theta}
\right],
$$

并停止 $\hat\epsilon_\phi-\epsilon$ 对 $\theta$ 的梯度。这样扩散模型只作为批评者（critic）提供方向，反向传播只经过可微渲染器。$w(t)$ 是与噪声水平相关的权重；论文在 Imagen 上使用 classifier-free guidance：

$$
\hat\epsilon_\phi(x_t;y,t)
=(1+\omega)\,\epsilon_\phi(x_t;y,t)-\omega\,\epsilon_\phi(x_t;\varnothing,t),
$$

其中 $\varnothing$ 是空文本条件，$\omega$ 是引导强度。论文使用很大的 $\omega$ 来增强文本对齐，但这也带来过饱和和伪影。SDS 不是对扩散损失的严格最小化；它更像是在参数空间里沿着 score 方向“采样”，所以随机时间步、视角增广和正则化对稳定性非常重要。

**场景表示。** DreamFusion 使用 mip-NeRF 360 风格的 NeRF 变体。NeRF 对每个三维位置输出密度和颜色（论文使用反照率 albedo），通过体渲染得到图像。为了让生成结果可重打光，论文在渲染时使用 Lambertian 着色模型，并在训练中随机改变光照；为了让几何更干净，它限制场景在固定包围球内，加入对密度、法线方向和不透明度的正则项，并避免相机附近出现高密度漂浮物。NeRF 的可微体渲染是整个系统能把图像空间梯度传回三维参数的接口。

**视角与提示。** 训练时从随机方位角、俯仰角和视场采样相机。由于 2D 扩散模型没有真正的三维概念，论文按相机方向在文本提示后追加“front view / side view / back view / top view”等后缀，让先验在不同视角下看到符合方向的描述；同时用随机视角范围覆盖更多视角，减少过拟合到少数相机位置。论文还发现，只优化 albedo 图容易让模型“画”出看似正确的颜色却缺少几何，于是加入带光照的渲染和无纹理着色图，迫使 NeRF 的几何本身承担形状信息。

**数据流。** 文本 $y$ 经过文本编码器得到条件；随机相机 $c$ 生成射线并从 NeRF 渲染一张低分辨率图像 $x\in\mathbb{R}^{3\times H\times W}$；随机采 $t$ 与 $\epsilon$ 得到 $x_t$；冻结的 Imagen 预测 $\hat\epsilon$；计算带 CFG 的噪声残差并用 SDS 反传到 NeRF 参数。重复更新后，渲染新视角、打光或导出网格。注意整个过程中没有“先训练一个 3D 生成网络”这一步，每个提示对应一次独立的 NeRF 优化。

### 4. 数据、训练与实验设置

DreamFusion 不使用任何三维训练数据，也不训练新的 2D 模型。2D 先验是已在大规模图文对上预训练的 Imagen，论文使用其 64×64 图像分辨率版本；优化时扩散模型的参数全部冻结。每个文本提示对应一个独立的三维场景，需要从随机初始化开始进行大量迭代（论文工作使用上万次迭代量级的优化，具体数字以原文附录为准）。作者在 TPU 上进行优化，并在论文中给出了不同提示下的生成图、法线、深度、albedo 以及重打光结果。

评测分三部分。自动指标沿用 Dream Fields 的设置：从 COCO 验证集中选取 153 条以物体为中心的文本提示，用 CLIP R-Precision 检查“给定一张渲染图，能否在干扰提示中检索回正确提示”。为了分别观察外观和几何，论文在颜色渲染、albedo 渲染和无纹理渲染（textureless）上分别计算 R-Precision；无纹理渲染去掉颜色纹理，只保留几何着色，因此更能反映几何是否合理。同时进行人类偏好研究，让受试者在文本一致性和 3D 质量等维度上比较不同方法。由于没有对应的真实三维资产，无法像重建任务那样计算 Chamfer 距离或 PSNR，这也是论文主要依赖单视角 CLIP 指标和人工评价的原因。

对比基线包括 Dream Fields、CLIP-Mesh，以及在相同 NeRF 表示下重新实现的 Dream Fields。值得注意的是，后两者在训练时直接使用 CLIP，因此 CLIP R-Precision 对它们更“友好”；DreamFusion 并不在训练中使用 CLIP，只在 2D 扩散先验上优化。消融实验从简化模型开始，逐步添加视角增广（ViewAug）、视角依赖提示（ViewDep）、带光照渲染（Lighting）和无纹理几何约束（Textureless），并分别在颜色、带光照和无纹理渲染上评估，以区分“画得像”和“长得对”。论文还展示了不同 CFG 权重、不同相机采样范围和不同正则项对结果的影响。

### 5. 主要结果与证据

在自动指标上，论文报告 DreamFusion 在颜色渲染和无纹理渲染上均优于 Dream Fields、CLIP-Mesh 以及增强版的 Dream Fields 重实现；在无纹理几何指标上的优势尤其说明它不只是把 2D 纹理贴在平面上。考虑到基线在训练时直接使用 CLIP，而 DreamFusion 只把扩散模型当作先验，这个结果更有说服力。人类研究中，受试者更倾向选择 DreamFusion 的结果，认为它们更符合提示并在三维观感上更好；论文还展示了多组不同类别提示的定性结果，包括动物、人物、物体和较复杂的场景。

消融实验提供了机制层面的证据。只使用单一或少量视角时，模型会把“正面”的纹理和形状复制到多个方向上；扩大视角范围（ViewAug）能显著改善几何一致性。把相机方向作为文本后缀（ViewDep）帮助扩散先验区分不同视角，减少正面内容重复出现。同时优化带光照渲染（Lighting）能让反照率、法线和深度更一致；无纹理几何约束（Textureless）则进一步迫使优化关注形状。论文还指出，颜色渲染上的 CLIP R-Precision 可能被贴图和过饱和欺骗，而纹理去除后的几何评估更能区分方法。

定性结果方面，DreamFusion 能生成具有合理法线、深度和表面的三维物体，支持在新视角下观察、重打光和导出网格；生成结果可以组合到更大的场景中。论文展示了不同时间步、不同引导权重下的变化，并指出 CFG 能让结果更贴合文本，但过大时会出现颜色过饱和、边缘锐化不自然等问题。需要强调的是，论文的主要证据是“2D 扩散先验+NeRF 优化”能产生连贯的三维资产，以及各设计在消融中的相对贡献；它并不是对“3D 生成质量”的绝对度量，也没有与真实三维数据做几何误差对比。

### 6. 局限与影响

最著名的局限是 Janus（双面神）问题：物体在不同方向重复出现“正面”或正对相机的纹理与结构，例如多张脸、多个正面。这来自 2D 扩散先验的视角偏见、训练时各视角独立优化以及缺乏显式三维一致性约束。view-dependent prompting、视角增广和光照渲染能缓解，但不能根治。第二个局限是质量与分辨率：64×64 的 2D 先验限制了细节，生成结果常出现模糊、过饱和、几何扁平或表面不合理；NeRF 的密度场还可能产生漂浮物、半透明壳和法线错乱。第三个局限是速度：每个提示都要单独优化 NeRF，需要上万次迭代和大量扩散模型查询，无法像前馈生成器那样即时输出三维资产。第四个局限是可控性与物理可用性：文本难以精确控制尺寸、拓扑、关节和物理属性；NeRF 导出的网格未必水密，不能直接拿去做接触仿真。第五个局限是评测：CLIP R-Precision 是单视角 2D 指标，无法衡量真正的多视角一致性和几何正确性，而人类研究成本高、规模有限。

尽管如此，这篇论文的影响很大。它把 SDS 变成 text-to-3D 的基础组件，启发了大量后续工作：Magic3D 用粗到细的 NeRF 与网格两阶段提升分辨率与速度；ProlificDreamer 从变分角度改进 SDS，缓解过饱和与多样性问题；许多 3DGS 时代的 text-to-3D 方法把 NeRF 换成显式高斯，在实时渲染和可编辑性上取得进展；SDS 还被推广到 image-to-3D、4D 生成、数字人、场景编辑和物理仿真资产生成。它也留下一个清晰的研究议程：如何用多视角扩散模型、前馈三维生成器、更好的三维一致性和几何监督，替代“单视角 2D 先验 + 逐场景优化”的范式。对具身智能而言，DreamFusion 提供了生成仿真资产的起点，但要把资产用于 sim-to-real，还需要处理尺度、碰撞体、材质和物理参数，并验证生成的外观是否支持可靠的感知与控制。

### 7. 阅读路线与思考题

建议先补三块背景：NeRF 的体渲染与位置编码、DDPM 的前向加噪与噪声预测、classifier-free guidance 的公式。然后重点读 DreamFusion 第 3 节（SDS 的定义与扩散损失的比较）、第 4 节（场景表示、视角与提示、正则化）和第 5 节（CLIP R-Precision、人类研究与消融）；附录中关于概率密度蒸馏的推导值得反复看，它解释了“为什么省掉 U-Net 雅可比仍然能得到有效方向”。之后读 Dream Fields 理解 CLIP 引导，读 Magic3D 与 ProlificDreamer 理解后续改进，读 3DGS 原始论文理解显式表示如何改变可微渲染和优化的成本结构。项目主页的 gallery 与网格导出可以直观感受“NeRF 优化”到“可重打光资产”的流程，但不要把它当作三维重建精度验证。

带着以下问题阅读：第一，写出 SDS 的完整梯度推导，标出哪一项来自 U-Net 雅可比，为什么省略它既省计算又改善结果？第二，停止 $\hat\epsilon-\epsilon$ 的梯度在数学上等价于什么假设？第三，CFG 的 $\omega$ 如何影响文本对齐、饱和度和几何？第四，Janus 问题是如何产生的，view-dependent prompting 和随机视角分别解决了哪一部分？第五，为什么论文要用无纹理渲染评估几何，CLIP R-Precision 有什么根本局限？第六，如果换成 3DGS 或 mesh 作为 $g(\theta)$，SDS 的梯度、可微渲染和初始化会发生什么变化？第七，DreamFusion 的“2D 先验”能否服务具身仿真？要生成一个可抓取的杯子，还需要哪些几何、物理与感知层面的验证？如果能把 SDS 梯度、NeRF 体渲染和 3DGS 的 alpha 混合写成同一套“可微渲染 + 先验打分”的语言，就抓住了这门课的主线。

## 扩展论文

- [DreamFusion](https://arxiv.org/abs/2209.14988)
- [NeRF](https://arxiv.org/abs/2003.08934)
- [DDPM](https://arxiv.org/abs/2006.11239)
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)
- [Dream Fields](https://arxiv.org/abs/2112.11446)
- [Magic3D](https://arxiv.org/abs/2211.10440)
- [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)

## 官方资源

- [论文（arXiv）](https://arxiv.org/abs/2209.14988)
- [项目主页](https://dreamfusion3d.github.io/)

## 学习仓库与补充资料

- [stable-dreamfusion（社区实现）](https://github.com/ashawkey/stable-dreamfusion)
- [threestudio（text-to-3D 框架）](https://github.com/threestudio-project/threestudio)
- [3D Gaussian Splatting 项目页](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

## 读完要能回答

1. SDS 的梯度公式是什么？为什么可以把 ε̂−ε 停止梯度，省略 U-Net 雅可比会带来什么好处和偏差？
2. classifier-free guidance 的 ω 如何影响文本对齐、过饱和与几何一致性？
3. NeRF、显式点云、mesh 和 3DGS 在可微渲染、几何提取、内存与仿真接口上如何取舍？
4. Janus 问题为什么会出现？view-dependent prompting、随机视角和无纹理渲染各自缓解了哪一部分？
5. 为什么 CLIP R-Precision 不能充分评价三维几何？论文如何用 textureless 渲染和消融补足？
6. DreamFusion 为什么每个提示独立优化，而不是训练一个前馈 text-to-3D 生成器？该范式的成本与收益是什么？
7. 如果要让生成的 3D 资产用于具身仿真，还需要验证哪些几何、物理与感知属性？sim-to-real 的核心差距是什么？

## 机制实验（本地可跑）

在 impl/ 中实现可微点云渲染器，比较目标视角直接监督与基于 GMM toy 2D 先验的 SDS；报告评估视角图像 MSE/PSNR 与点云 Chamfer，并说明 toy 先验的来源和边界。

## 真实任务（作品集）

用 threestudio 或 stable-dreamfusion + 预训练 Stable Diffusion 对一组文本提示运行真实 DreamFusion 级 text-to-3D，比较 CLIP R-Precision、人工偏好、多视角一致性与网格质量；再尝试 3DGS 变体，并把导出的水密网格导入物理引擎检查碰撞与抓取可用性。

## 完成标准

- [ ] 能推导 SDS 梯度并解释 stop-gradient 与省略 U-Net 雅可比的含义
- [ ] 能说清 NeRF 体渲染、3DGS 混合与点云 splat 的区别及各自梯度链路
- [ ] 能解释多视角一致性、Janus 问题和 CFG/视角提示的作用
- [ ] 能读懂 impl 的点云渲染、GMM 去噪器与 SDS 代理损失并复现指标
- [ ] 能诚实区分 toy 机制实验、论文结果和真实 text-to-3D/sim-to-real 任务

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：44 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM](../44-3d-vision/README.md) · [下一站：46 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy →](../46-embodied-vla/README.md)
