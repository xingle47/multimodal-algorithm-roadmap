# 27 · 图像编辑与可控生成

> G · 生成模型（选修）　｜　选修　｜　主论文：**Adding Conditional Control to Text-to-Image Diffusion Models**

> **提示**：先完成 diffusion-models 的 DDPM 与 CFG 推导；本课实验是 2D 机制验证，不产生图像质量或空间控制结果，完整的 ControlNet 训练与评测见 real_practice。

## 先修

26 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance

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

文生图只靠提示词难以控制姿态、边缘、深度和布局，图像编辑还要求保留已知区域。ControlNet 用「冻结底座 + 可训练编码器副本 + 零卷积」把空间条件接入 Stable Diffusion，是可控生成的基础范式；理解它，才能读懂 inpainting、img2img、IP-Adapter 等编辑与条件方法。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

文本到图像扩散模型（Stable Diffusion 等）让用户用一句提示词生成图像，但提示词对空间结构的控制很弱：很难精确指定人物的姿态、建筑轮廓、物体位置，或者要求“只改这块区域、其余保持原样”。图像编辑与可控生成要解决的就是这个问题。它大致包含三类任务：局部重绘（inpainting）、风格或外观编辑（img2img、风格迁移等）和结构控制（用 Canny 边缘、深度图、姿态骨架、语义分割等引导生成）。这三类任务共享同一个核心思想——把额外的图像或掩码变成**条件**，在去噪过程中注入扩散网络。

本课以 ControlNet（ICCV 2023）为主论文。ControlNet 要回答的是：如何把一个已经用海量数据训练好的大扩散模型“锁定”，在不破坏其生成能力的前提下，接入一个新的空间条件，并且只用较小的数据和算力完成训练。它的答案是“可训练副本 + 零卷积”。作为对照，后续的 IP-Adapter 要回答另一个问题：如何用一张参考图像而不是一段文本作为提示；它通过解耦的交叉注意力把图像特征注入到冻结的扩散模型中。两者的共同点是冻结底座、只训练轻量分支，区别在于注入的位置和表示形式。学完本课，应当能沿着条件扩散、classifier-free guidance、ControlNet 的零卷积、掩码式重绘这条线，解释条件如何改变去噪分布，并能读懂一个条件生成模型的数据流与张量形状。

## 2. 前置知识

需要先掌握扩散模型基础（对应 `diffusion-models` 一课）：前向加噪过程、线性或余弦的 $\beta$ 调度、$\epsilon$-prediction 训练目标、DDPM/DDIM 采样，以及 classifier-free guidance。还需要 Transformer 和注意力机制的基础知识，因为 Stable Diffusion 的 U-Net 中每个基本块都混合了 ResNet 与视觉 Transformer（含自注意力和对文本的交叉注意力）。会读写 PyTorch 的 `nn.Module`、卷积、上采样、残差块和 `torch.cat`，会看张量形状即可。

图像编辑方面，只需要知道：inpainting 用一张二值掩码 $\mathbf M$ 指定“要改的区域”，img2img 从带噪的源图出发做部分去噪，ControlNet 使用与目标图对齐的控制图。这里的“对齐”既包括空间分辨率对齐，也包括语义对齐：边缘图给出的线、深度图给出的前后关系、姿态图给出的关节点位置，必须和目标图处于同一画幅。

## 3. 核心概念与公式

**前向加噪与去噪目标。** 设训练图像（或 VAE 编码后的潜变量）为 $\mathbf x_0$，噪声调度满足 $\alpha_t=1-\beta_t$，$\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$。前向过程有闭式采样：

$$
q(\mathbf x_t\mid \mathbf x_0)=\mathcal N\left(\sqrt{\bar\alpha_t}\mathbf x_0,(1-\bar\alpha_t)\mathbf I\right),
$$

等价地，采样时可以直接写成

$$
\mathbf x_t=\sqrt{\bar\alpha_t}\mathbf x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(\mathbf 0,\mathbf I).
$$

训练时让网络预测噪声。条件扩散把文本条件 $\mathbf c_t$、空间条件 $\mathbf c_f$ 和时间步 $t$ 一并输入，损失为

$$
\mathcal L(\theta)=\mathbb E_{\mathbf x_0,\epsilon,t,\mathbf c_t,\mathbf c_f}\left[\left\|\epsilon-\epsilon_\theta(\mathbf x_t,t,\mathbf c_t,\mathbf c_f)\right\|_2^2\right].
$$

其中 $\mathbf x_t$ 由上式从 $\mathbf x_0$ 和 $\epsilon$ 构造。本文的 ControlNet 训练目标就是这个普通的扩散损失；创新不在损失函数，而在网络如何接入新条件。

**反向去噪。** DDPM 的祖先采样从 $\mathbf x_T\sim\mathcal N(\mathbf 0,\mathbf I)$ 开始，每一步用网络预测的噪声 $\epsilon_\theta$ 计算后验均值：

$$
\mathbf x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\left(\mathbf x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(\mathbf x_t,t)\right)+\sigma_t\mathbf z,\qquad \mathbf z\sim\mathcal N(\mathbf 0,\mathbf I).
$$

最后一步通常不加噪声。DDIM 等加速采样器会改写这条更新式，但“条件通过 $\epsilon_\theta$ 进入每一步去噪”这一点不变。

**零卷积与控制分支。** ControlNet 把一个预训练的网络块 $\mathcal F(\cdot;\Theta)$ 锁定，再复制一个参数为 $\Theta_c$ 的可训练副本。记零卷积为 $\mathcal Z(\cdot;\Theta_z)$，即权重和偏置都初始化为零的 $1\times1$ 卷积。对单个块，论文给出的形式是

$$
\mathbf y_c=\mathcal F(\mathbf x;\Theta)+\mathcal Z\left(\mathcal F\left(\mathbf x+\mathcal Z(\mathbf c;\Theta_{z1});\Theta_c\right);\Theta_{z2}\right).
$$

在训练开始时 $\mathcal Z(\cdot)=0$，于是 $\mathbf y_c=\mathcal F(\mathbf x;\Theta)$：整个网络的行为与原始底座完全一致，新分支不会把随机噪声注入深层特征。注意零卷积并不等于“这个分支永远不学习”。对 $\mathcal Z$ 的权重 $W_z$，损失梯度形如 $\partial\mathcal L/\partial W_z=(\partial\mathcal L/\partial\mathbf y)\,\mathbf h^\top$，只要上游梯度与输入特征 $\mathbf h$ 非零，梯度就非零，权重会在第一步更新后离开零点。可训练副本的输入由 $\mathbf x$ 和条件共同决定，因此它从一开始就在原模型的特征上工作，只是最初其输出被零卷积乘成了零。

**Classifier-free guidance（CFG）。** 训练时以一定概率把条件替换成空条件（ControlNet 训练时把 50% 的文本提示替换为空串），推理时同时计算条件预测 $\epsilon_c$ 和无条件预测 $\epsilon_{uc}$，再做外推：

$$
\tilde\epsilon=\epsilon_{uc}+\beta_{\mathrm{cfg}}\left(\epsilon_c-\epsilon_{uc}\right).
$$

$\beta_{\mathrm{cfg}}=1$ 退化为普通条件采样；$\beta_{\mathrm{cfg}}=0$ 变成无条件采样；$\beta_{\mathrm{cfg}}>1$ 增强条件一致性，但会牺牲多样性，过大时出现颜色过饱和、构图单一等问题。本课实验里把条件标签换成 null 类来得到 $\epsilon_{uc}$，正是 CFG 的标准做法。

**ControlNet 的 CFG 分辨率加权（CFG-RW）。** 当 ControlNet 的条件同时加到 $\epsilon_c$ 和 $\epsilon_{uc}$ 时，两者中的控制项可能相互抵消；当只加到 $\epsilon_c$ 时，控制又会过强。论文提出先给 $\epsilon_c$ 注入条件，再按每个 U-Net 块的分辨率给控制连接乘权重

$$
w_i=\frac{64}{h_i},
$$

其中 $h_i$ 是第 $i$ 个块的空间边长（取值从 8 到 64），从而在无文本提示等困难场景下减弱 CFG 与控制的冲突。

**inpainting、img2img 与 IP-Adapter。** 掩码式重绘可以看成一种“已知区域条件”：每一步把已知区域替换为原图在该噪声水平下的内容，

$$
\tilde{\mathbf x}_{t-1}=\mathbf M\odot \mathbf x_{t-1}^{\mathrm{known}}+\left(\mathbf 1-\mathbf M\right)\odot \mathbf x_{t-1}^{\mathrm{sampled}},
$$

其中 $\mathbf M$ 在已知区域为 1。img2img 则从源图加噪到某个中间时间步，再以文本提示做剩余去噪；加噪强度越大，结果越偏离原图。IP-Adapter 用解耦交叉注意力把图像提示加入文本交叉注意力之外的另一条通路：

$$
\mathbf Z'=\mathrm{Attn}(\mathbf Q,\mathbf K_t,\mathbf V_t)+\lambda\,\mathrm{Attn}(\mathbf Q,\mathbf K_i,\mathbf V_i),
$$

其中 $\mathbf K_i,\mathbf V_i$ 由图像编码器特征经独立投影得到，$\lambda$ 控制图像提示强度；文本通路和图像通路因此可以分别调节，也能与 ControlNet 一起使用。

## 4. 模型结构 / 算法流程与数据流

**Stable Diffusion 的结构。** 以 SD v1.5 为例，U-Net 由编码器、中间块和带跳连的解码器组成，编码器与解码器各有 12 个块，加上中间块共 25 个块。512×512 的 RGB 图像经 VAE 编码成 64×64 的 4 通道潜变量；文本提示用 CLIP 文本编码器变成 token 序列，在 U-Net 各块的交叉注意力中注入；时间步用位置编码加一个 MLP 注入。

**ControlNet 的接入方式。** 锁定原 U-Net 全部参数，复制其中的 12 个编码块和 1 个中间块作为可训练副本。条件图 $\mathbf c_i$（同样是 512×512）先经过一个很小的条件编码器，它由四层 $4\times4$ 卷积、步长 2、通道数依次为 16、32、64、128 的卷积层组成，输出 64×64 的特征；再经零卷积对齐通道，与潜变量相加后送入可训练副本。副本的 13 个输出特征图各经一个零卷积，分别加到锁定 U-Net 的 12 个跳连和中间块上。因此网络前向的输出仍是“原 U-Net + 零卷积送来的控制修正”。

**训练时的数据流。** 对一张 512×512 图像：VAE 编码得到 $\mathbf z_0$（4×64×64），从 $\mathbb N(\mathbf 0,\mathbf I)$ 采样 $\epsilon$，随机取 $t$，得到 $\mathbf z_t$；条件图经过条件编码器；文本提示经过 CLIP（训练时有一半概率被替换为空串）；锁定底座与可训练副本共同预测 $\epsilon$，对预测与真实噪声算均方误差。反向传播只更新条件编码器、可训练副本和所有零卷积；锁定底座的参数不接收梯度。论文报告，相比直接优化 Stable Diffusion，加入 ControlNet 后单次训练迭代约多 23% 显存、多 34% 时间（A100 40GB 上的测量），这来自可训练副本的前向和反向，但省掉了锁定编码器的梯度计算。

**条件与数据规模。** 论文测试了 Canny 边缘、Hough 线、用户涂鸦、人体关键点、语义分割（ADE20K）、表面法线、深度、卡通线稿等条件。条件图由现成算法从图像生成，例如 Canny 检测器、OpenPose、MiDaS 深度估计、ADE20K 分割等。不同条件的训练数据规模不同，论文强调从少于 5 万到超过百万的规模都能工作；附录报告 Canny 版本使用约 300 万对图文数据、在 A100 80GB 上累计约 600 GPU 小时。训练配置包括 batch size 32、学习率 $1\times10^{-5}$、$512\times512$ 分辨率，底座为 SD v1.5。

**推理时的流程。** 给定文本提示和控制图：先对控制图做条件编码，对文本做 CLIP 编码；从纯噪声开始，每一步分别在条件与无条件分支下预测噪声，按 CFG 公式组合，再做一步采样；在无文本提示时用 CFG-RW 给 13 个控制连接按 $w_i=64/h_i$ 加权；多个 ControlNet（例如同时提供深度和姿态）只需把各自的零卷积输出加到同一个底座上。训练中观测到的“突然收敛”现象是指：由于零卷积保护了底座，生成质量在整个训练过程中保持稳定，但模型可能在某个训练步附近（论文示例约为 6133 步）突然开始遵循输入条件，而不是逐渐学会；论文通常观察到它发生在 1 万步以内。

**本课实验的数据流（2D toy）。** 实验使用四个二维高斯模式，中心为 $(\pm1,\pm1)$、标准差 0.15，类别 $y\in\{0,1,2,3\}$ 作为“条件”，另设 null 类索引 4。去噪器输入 $\mathbf x_t\in\mathbb R^{B\times2}$、时间步 $t\in\mathbb R^{B}$、类别 $y\in\mathbb R^{B}$；时间编码输出 $B\times32$，类别嵌入输出 $B\times16$，拼接后是 $B\times(2+32+16)=B\times50$，经 128→128→2 的 MLP 输出噪声 $\hat\epsilon\in\mathbb R^{B\times2}$。训练 1500 步、batch 256，随机把 10% 的标签换成 null 类。采样时每个时间步先算条件与无条件的噪声预测，再按 CFG 公式组合；50 步 DDPM 从标准高斯采样。零卷积对照实验则冻结这个去噪器，把“条件控制”做成一个可训练分支：输入为 $(\mathbf x_t,t,y)$ 拼接成的 $B\times(2+32+4)=B\times38$ 向量，经两层 MLP 得到 $B\times64$ 特征，再过零卷积得到 $B\times2$ 的残差，加到底座的无条件噪声预测上，目标是逼近条件噪声预测。初始化时残差严格为 0。

## 5. 训练目标与推理流程

**训练目标。** 无论是无条件扩散、条件扩散还是 ControlNet，训练的回归目标都是前面那条 $\epsilon$ 的均方误差。ControlNet 的区别在于参数分组：$\Theta$（底座）被锁定，只有 $\Theta_c$（可训练副本）、条件编码器和零卷积参数 $\Theta_z$ 需要优化。训练样本是“图像 + 文本 + 条件图”的三元组；文本有 50% 概率被替换为空串，使模型在没有提示词时也能依靠条件图理解语义。条件图来自现成算法，不需要人工标注一致的控制图数据集。由于底座不更新，过拟合和数据规模较小带来的灾难性遗忘风险显著降低。

**为什么小数据也能训练。** 大模型已经内化了从噪声到自然图像的映射，ControlNet 只需学习“条件特征如何影响生成”这一增量映射。零卷积使训练起点严格等于底座，初始输出不会被随机权重破坏；可训练副本仍然保留了预训练权重的语义能力。论文的消融实验把零卷积换成普通高斯初始化卷积后，效果明显退化，说明“从恒等映射开始”是关键；把可训练副本换成单层卷积（ControlNet-lite）则在没有提示或提示不充分时表现更差，说明复用深层编码器很重要。

**推理流程。** 文本提示经 CLIP 编码；条件图经条件编码器；在扩散的每一步，用底座 + 控制分支计算 $\epsilon_c$，用底座（不接控制）计算 $\epsilon_{uc}$，按 CFG 组合；采样器根据 $\tilde\epsilon$ 更新。实际使用时还要选择控制强度（等价于缩放零卷积输出）与 CFG 强度：控制强度太高会压过文本、产生僵硬或伪影；CFG 太高会降低多样性。CFG-RW 提供的是按分辨率降低控制连接权重的方案，处理“无提示”等极端情况。

**编辑流程。** inpainting 先由用户给掩码，扩散的每一步把已知区域替换为原图在对应噪声水平下的内容，只让掩码内生成；source 图和 mask 的质量直接决定边缘是否自然。img2img 用“加噪强度”控制保真与改写的平衡，更适合风格改写；ControlNet 用“结构条件”控制布局，适合“保持同样的姿态/轮廓但换内容”；如果用户给的是参考图像而不是结构图，IP-Adapter 通过图像交叉注意力把外观特征注入，可以同时保留文本对语义的控制。实际系统通常把这几类条件组合：掩码 + 边缘 + 文本，或参考图 + 文本 + 姿态。

## 6. 关键设计取舍与常见误区

第一，**为什么冻结底座，而不是直接微调或 LoRA？** 直接微调容易在有限条件下过拟合、遗忘原模型的广泛能力，并且需要保存/分发另一份大权重；ControlNet 的锁定副本保持原模型，用新增分支承载条件。代价是新增了一部分参数和推理开销。LoRA 等低秩适配器更省参数，但它改变的是原层权重，ControlNet 则是增加一条空间特征通路，两者解决的问题并不完全相同。

第二，**为什么只复制编码器和中间块，而不是整个 U-Net？** 编码器提取的深层语义和空间结构是条件控制最需要的，可训练副本的输出通过跳连直接影响带空间细节的解码器；只复制编码器加中间块（12+1 个块）已经能提供 13 条跨层连接，同时控制参数量和显存。条件图在进入副本前先经零卷积注入，这样初始化时条件对副本输入没有扰动。

第三，**零卷积不是“零参数”也不是“冻结分支”。** 它初始权重和偏置为零，因此初始输出为零；但卷积输入特征非零时，权重会收到非零梯度。训练的第一步零卷积输出为零，真正开始传递条件是在权重离开零之后。理解这一点，才能把“保护底座”和“逐渐学习”统一起来。另一个细节是：第一步时零卷积的更新依赖其输入和上游梯度，因此如果一个分支的输入本身也来自零卷积输出（例如条件注入路径），它的梯度传播顺序会略有不同；这种“顺序解锁”是训练动态的一部分。

第四，**CFG 不是“越大越好”。** 过大的引导会降低样本多样性、造成饱和和风格僵硬；在 ControlNet 场景中，控制既要影响 $\epsilon_c$，也可能影响 $\epsilon_{uc}$，当两者都带相同控制时，引导差分会把控制抵消；只加在条件分支时又可能过强。CFG-RW 正是为此按块分辨率调权。无文本提示时 CFG 的打分差异可能完全来自文本分支的空与空，因此需要用空基准和加权控制来处理。

第五，**“突然收敛”不是训练异常。** 模型可能在很长时间内看起来只生成高质量但不受控的图像，然后突然学会遵循条件。这是因为零卷积让模型一开始就在原分布上，条件特征（以及可训练副本）需要学习如何影响去噪方向，而不是学习如何生成图像。评估训练时应看条件一致性，不能只看 loss 曲线。

第六，**ControlNet 不是万能编辑器。** 控制图必须与目标画幅像素对齐；控制图的提取方法会引入偏差（边缘阈值、深度估计误差、姿态检测失败），错误的条件图会直接变成错误的结构。ControlNet 也不会自动获得 3D 一致性、长程语义推理或细粒文字渲染能力，这些仍受底座限制。对于“改颜色/轻微风格”这类任务，低强度 img2img 或 inpainting 往往更简单、更便宜；ControlNet 的优势在结构约束明确时。

第七，**IP-Adapter 与 ControlNet 控制的对象不同。** ControlNet 控制“空间结构”（边缘、深度、姿态、分割），IP-Adapter 控制“图像提示/外观语义”（例如参考人物、产品、画风）；IP-Adapter 不是空间条件的方法，二者可以组合。不要把图像提示接入和空间控制混为一谈，也不要认为“加了参考图就自动满足姿态约束”。

## 7. 与本课机制实验的对应

本课 `impl/run.py` 做了两个环节。

**环节一：条件 DDPM 与 CFG。** 在合成的四模式 2D 数据上训练带 null 类的小去噪器（23,378 个参数，T=50，batch=256，1500 步）。用每个类别采样 1000 个点，把最近模式是否命中目标类别作为“条件准确率”。默认 GPU 运行结果为：CFG 强度 0 时准确率 0.2520（接近四分类先验），四个模式的样本数为 `[1029, 935, 1009, 1027]`，说明无条件采样覆盖了全部模式；强度 1、2、4 时准确率均为 1.0000，平均到目标中心的距离从 0.1907 依次降到 0.1054、0.0656，说明引导越强条件越“收紧”，同时样本围绕目标的方差也在缩小。这正是 CFG 用多样性换条件一致性的玩具版证据。强制 CPU 运行时（同代码、同 seed，设备 cpu）准确率 0.2577、强度 1 时为 1.0000、距离 0.1844，数值略有不同是因为 CPU 与 CUDA 的随机数序列不同；关键结论稳定。

**环节二：零卷积控制分支。** 冻结训练好的去噪器，用 null 分支作为底座，训练一个小控制分支去拟合“条件预测减去无条件预测”的残差。初始化时零卷积输出严格为 0：`zero_conv_init_max_abs_correction=0.000000`。训练 300 步后，固定评估集上的误差从 0.5432 降到 0.0151，下降 97.22%，零卷积权重绝对值之和从 0 变成 12.6249（默认 GPU 运行）；强制 CPU 时误差从 0.5612 降到 0.0222，下降 96.04%，耗时 9.88 秒。这说明零卷积的“从恒等映射出发、逐渐注入条件”是可以在小规模上复现的。

需要明确：这个实验用的是离散类别条件，不是空间控制图；控制分支是一个独立的 MLP 控制通路，而不是 ControlNet 中“复制 12 个编码块、把 13 个特征图加回跳连”的完整架构。因此它验证的是条件去噪、CFG 和零卷积的机制，而不是论文中的图像质量指标。论文结果见 `paper/README.md`。

## 8. 自测与论文阅读提示

合上讲义后，尝试回答：为什么零卷积在初始状态下不改变底座输出，却仍然能训练？CFG 的 $\beta_{\mathrm{cfg}}$ 如何影响条件和多样性？为什么 ControlNet 只复制编码器和中间块而不复制解码器？为什么训练时要把一半文本提示替换为空串？为什么无提示时普通 CFG 会失效，CFG-RW 怎样缓解？inpainting 的已知区域混合和 ControlNet 的结构条件有什么区别？IP-Adapter 的交叉注意力与 ControlNet 的零卷积分别注入什么信息？

阅读路线建议：先读 ControlNet 论文（arXiv:2302.05543）第 3.1 节的结构公式和第 3.2 节的 Stable Diffusion 接入细节，再读第 3.3 节的训练设置、突然收敛和 50% 空提示，随后读 3.4 节的 CFG-RW 与多 ControlNet 组合，最后读第 4 节的用户研究和消融实验（对照表 1 的平均排名、ADE20K IoU 和深度条件的大规模模型对比）。想深入条件扩散，读 Classifier-Free Diffusion Guidance（arXiv:2207.12598）；想理解潜空间和 U-Net 结构，读 Latent Diffusion（arXiv:2112.10752）；想了解图像提示，读 IP-Adapter（arXiv:2308.06721）。对照官方仓库 `lllyasviel/ControlNet` 时，重点看 `cldm/model.py` 中的 `ControlNet` 与 `cldm/cldm.py` 中的零卷积初始化；再用 Hugging Face Diffusers 的 ControlNet 管线确认条件图编码和 `controlnet_conditioning_scale` 在推理时作用在哪一步。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Adding Conditional Control to Text-to-Image Diffusion Models
- 作者：Lvmin Zhang, Anyi Rao, Maneesh Agrawala
- 发表：ICCV 2023（2023）
- arXiv：<https://arxiv.org/abs/2302.05543>
- 本地英文原文：尚未下载（PDF 不提交到 Git）

### 1. 研究背景与问题

扩散模型在文本到图像生成上取得了令人印象深刻的结果，Stable Diffusion 这类潜空间扩散模型已经能根据一句话生成高质量图片。但文本是一种“低带宽”的控制接口：用户可以描述“一个穿红衣服的人”，却很难用一句话精确指定人物的手势、建筑的透视、物体之间的空间关系，或者要求输出严格贴合某一组边缘和深度。论文把这个问题描述为对“空间构图（spatial composition）”的控制不足，并指出用户往往需要反复改提示词、抽卡再修改，效率很低。

一个直接的想法是让用户额外提供一张图像作为条件，例如 Canny 边缘图、人体姿态骨架、深度图、表面法线或语义分割图。历史上，图像到图像翻译模型可以学习从条件图到目标图的映射；文本到图像扩散模型也已有一些控制手段，比如掩码、编辑指令、对注意力的操纵、个性化微调等。但论文认为，像深度到图像、姿态到图像这类问题仍然需要端到端的数据驱动学习，不能只靠“在去噪过程中加约束”或修改注意力完成。

真正的困难在于数据规模和训练稳定性。通用文本到图像模型使用了 LAION-5B 这样的数十亿级图文数据，而某个特定空间条件的公开数据集通常只有十万量级，论文指出这个差距可达数万倍。直接用这么小的数据去微调一个大型预训练模型，容易过拟合和灾难性遗忘。已有的参数高效方法（如适配器、低秩适配、限制参数量）可以缓解遗忘，但要处理复杂多变的自然条件图，还需要更合适的结构设计。论文因此要回答：能否在不破坏一个已经训练好的大扩散模型的前提下，用较少参数、适中的数据，把空间条件接入进去，并且训练鲁棒、可组合、可扩展？论文选择 Stable Diffusion 作为实现底座，把这个问题落成“把一个条件图像块接到预训练 U-Net 的编码器上”。

### 2. 核心贡献

第一，提出 ControlNet 这一网络结构。它把预训练网络块“锁定”（参数冻结），同时复制一份可训练副本；可训练副本接收外部条件，其输出通过“零卷积”接回锁定模型。零卷积的权重和偏置都初始化为零，因此训练开始时整个 ControlNet 的输出与原始模型完全一致，新分支不会把随机噪声注入大模型的深层特征，训练得以在保留底座能力的情况下逐步学习条件。

第二，将 ControlNet 接入 Stable Diffusion，并训练出一组可用的条件模型。论文覆盖 Canny 边缘、Hough 直线、用户涂鸦、人体关键点、语义分割（ADE20K）、表面法线、深度图、卡通线稿等条件；模型可以只使用条件图（无文本提示），也可以和文本提示一起使用，还支持把多个 ControlNet 的输出直接相加，从而同时使用多种条件。

第三，验证了训练的鲁棒性和可扩展性。论文报告 ControlNet 在小到五万以下、大到百万以上的数据上都能训练；深度条件版本只使用约 20 万训练样本、单张 RTX 3090Ti、约 5 天，就取得了与使用上千万图像和大量算力训练的商业模型“几乎不可区分”的结果（通过用户辨别实验衡量）。论文还展示了训练成本：相比直接优化 Stable Diffusion，加入 ControlNet 后每次训练迭代只需约多 23% 显存和 34% 时间。

第四，提出并分析训练中的“突然收敛现象”，以及推理时的 CFG 分辨率加权（CFG-RW）。前者说明模型通常不会平滑地逐渐学会条件，而是在某个训练步附近突然开始遵循条件；后者缓解了无条件文本提示时 CFG 与控制信号相互冲突的问题。论文用消融实验比较了零卷积、可训练副本和轻量版本的差异，并用用户研究、ADE20K 标签重建 IoU 等证据支撑结论。

第五，作者公开了代码和一系列预训练 ControlNet 权重，使这一结构从论文走进实际创作工具。论文的贡献不仅是“一个条件生成结果”，更是提供了一种可复用、可迁移到其他大型扩散模型的适配范式。

### 3. 方法与结构

ControlNet 首先定义一个通用网络块 $\mathcal F(\cdot;\Theta)$：它把输入特征图 $\mathbf x$ 变换成输出 $\mathbf y$。在图像扩散模型中，这样的块可以是 ResNet 块、含注意力的 Transformer 块等。ControlNet 锁定 $\Theta$，再复制一个参数为 $\Theta_c$ 的可训练副本，并引入两个零卷积 $\mathcal Z(\cdot;\Theta_{z1})$、$\mathcal Z(\cdot;\Theta_{z2})$。零卷积是 $1\times1$ 卷积，权重和偏置都初始化为零。论文给出的块级计算为

$$
\mathbf y_c=\mathcal F(\mathbf x;\Theta)+\mathcal Z\left(\mathcal F\left(\mathbf x+\mathcal Z(\mathbf c;\Theta_{z1});\Theta_c\right);\Theta_{z2}\right),
$$

其中 $\mathbf c$ 是外部条件向量。因为初始化时两个 $\mathcal Z$ 都输出零，所以 $\mathbf y_c=\mathbf y$：新结构在训练起点上等价于原网络，不会向预训练特征中注入“有害噪声”。同时，可训练副本保留了预训练权重，输入仍然是原特征加上条件分量，因此它一开始就是一个有能力的强骨干，只需要学习“如何让条件影响输出”。零卷积不是永远为零：它的输入特征非零、上游梯度非零时，权重会收到非零梯度，并在第一步后开始离开零点。论文在补充材料中给出了零卷积的梯度分析，并以“零卷积权重逐步从零增长”作为训练直观。

在 Stable Diffusion 上的具体做法是：SD 的 U-Net 有 12 个编码块、12 个解码块和 1 个中间块；ControlNet 只复制 12 个编码块和 1 个中间块作为可训练副本，把其 13 个输出分别通过零卷积加到锁定 U-Net 的 12 个跳连（skip connection）和 1 个中间块上。文本提示仍然由 CLIP 文本编码器编码，时间步由位置编码加 MLP 注入；条件图 $\mathbf c_i$ 先用一个很小的编码器 $\mathcal E(\cdot)$ 编码成与潜变量空间尺寸匹配的特征 $\mathbf c_f=\mathcal E(\mathbf c_i)$。该编码器由四层卷积组成，卷积核 $4\times4$、步长 2、通道数依次为 16、32、64、128，权重为高斯初始化，并与 ControlNet 一起训练。由于 SD 在 $512\times512$ 图像上使用 $64\times64$ 的潜变量，条件图也被映射到 $64\times64$ 的空间尺寸，这样才可与潜变量逐元素相加。

训练目标仍是标准的扩散噪声回归：

$$
\mathcal L=\mathbb E_{\mathbf z_0,t,\mathbf c_t,\mathbf c_f,\epsilon}\left[\left\|\epsilon-\epsilon_\theta(\mathbf z_t,t,\mathbf c_t,\mathbf c_f)\right\|_2^2\right],
$$

其中 $\mathbf z_t$ 由 $\mathbf z_0$ 加噪得到，$\mathbf c_t$ 是文本条件，$\mathbf c_f$ 是条件图编码后的特征。冻结的底座不更新；可训练副本、条件编码器和零卷积参数被优化。训练时，论文以 50% 的概率把文本提示 $\mathbf c_t$ 替换为空字符串。这样做的目的是让 ControlNet 学会直接从条件图（边缘、姿态、深度等）中理解语义，而不是依赖文本描述；在无提示推理时这一点尤其重要。

推理阶段，Stable Diffusion 的 CFG 写成 $\epsilon_{\mathrm{prd}}=\epsilon_{uc}+\beta_{\mathrm{cfg}}(\epsilon_c-\epsilon_{uc})$。ControlNet 的条件可以同时加到 $\epsilon_{uc}$ 和 $\epsilon_c$，也可以只加到 $\epsilon_c$。论文指出两种情况都有问题：同时加时，若没有文本提示，条件在两项中相同，CFG 的差分会抵消条件引导（引导失效）；只加到 $\epsilon_c$ 时，条件引导又会过强。为此论文提出 CFG 分辨率加权（CFG-RW）：先把条件图加到 $\epsilon_c$，再按每个 U-Net 块的分辨率给条件连接乘权重 $w_i=64/h_i$，其中 $h_i$ 为第 $i$ 个块的空间边长（如 8、16、…、64）。分辨率越低的深层块权重越小，从而在不损失太多控制力的前提下降低过强的引导。多个 ControlNet 组合时，无需额外的权重或线性插值，直接把各自零卷积后的输出加到同一个 U-Net 即可。

### 4. 数据、训练与实验设置

论文以 Stable Diffusion v1.5 为主要底座（图 3 也说明 v2.1 具有同样的 U-Net 结构），在潜空间训练。条件图由现成工具从训练图像生成：Canny 边缘检测、Hough/M-LSD 直线、HED 软边缘、MiDaS 深度估计、表面法线、ADE20K 语义分割、OpenPose 人体关键点以及用户手绘草图等。文本描述则来自图像-文本训练数据；论文强调不同条件的训练数据规模相差很大，论文报告的总体结论是：ControlNet 在小于 5 万到超过 100 万的规模上都能工作，且数据较小时效果仍然可用。附录给出的 Canny 条件版本使用约 300 万对图像-文本数据，并在 A100 80GB 上累计约 600 GPU 小时训练；基础超参数包括 batch size 32、学习率 $1\times10^{-5}$、训练分辨率 $512\times512$。

实验包含定性展示、消融、用户研究和条件一致性指标。条件方面如上一节所述，覆盖八类左右的图像条件，但每类条件都需要单独训练一个 ControlNet。对比的基线包括 PITI、Sketch-Guided Diffusion（使用不同边引导强度）、VQGAN、LDM 以及深度条件下的 Stable Diffusion v2 深度到图像模型（SDv2-D2I）。论文还提出两个消融变体：把零卷积替换成高斯初始化的标准卷积，以及把每个块的可训练副本替换成单个卷积层（称为 ControlNet-lite）。消融实验考察四种提示词场景：无提示、提示不足（只给“高质量、专业图像”之类默认提示）、与条件冲突的提示、完全描述内容的提示。用户研究使用 20 张未见过的草图、由 12 位用户对 5 种方法的输出按 1–5 分排序，分别评价“结果质量”和“对草图的忠实度”。深度条件还做了与 SDv2-D2I 的用户辨别实验：先用两者各 100 张图让 12 位用户学习区分，再生成 200 张图让用户判断来源。

训练动态方面，论文同意 ControlNet 的训练并不总是平滑的：由于零卷积保护了底座，每一步采样的图像质量都不错，但条件控制往往在某个时刻突然成立。图 4 的示例中模型在约 6133 步突然开始遵循条件，论文通常观察到这一现象发生在 1 万步以内，并称之为“突然收敛现象”。

### 5. 主要结果与证据

在定性结果上，论文展示 ControlNet 能在有提示、无提示、提示不足甚至提示与条件冲突时，生成符合 Canny 边缘、深度、姿态、分割等条件的图像；例如在无提示条件下，模型需要直接理解条件图中的语义内容，仍能得到与结构一致的目标图像。多种条件可以直接组合，例如深度与姿态同时使用。条件图本身的质量会直接影响结果，但论文给出的多样本结果显示了架构的通用性。

用户研究是论文最重要的定量证据之一。在草图控制任务上，论文用 20 张草图、12 位用户比较 PITI、Sketch-Guided Diffusion（两种边引导强度）、ControlNet-lite 和 ControlNet。按 1–5 分（越高越好）计算平均排名，ControlNet 的结果质量为 $4.22\pm0.43$、条件忠实度为 $4.28\pm0.45$，两个维度都高于列出的基线；ControlNet-lite 约为 $3.93$ 和 $4.09$，说明轻量变体也能用，但在语义理解上弱一些。该实验同时支持了“完整编码器副本更好”的论点。

在语义分割条件上，论文报告 ADE20K 标签重建的 IoU：ControlNet 为 $0.35\pm0.14$，高于 LDM 的 $0.31\pm0.09$、PITI 的 $0.26\pm0.16$、VQGAN 的 $0.21\pm0.15$ 以及 ControlNet-lite 的 $0.32\pm0.12$。这个指标衡量生成图像的语义区域与给定分割图的重合程度，数值并不高，但说明条件标签确实进入了生成过程。

在与工业模型的对比中，SDv2-D2I 使用了超过 1200 万张训练图像和数千 GPU 小时；论文训练的 ControlNet 深度版本只使用约 20 万样本、单张 RTX 3090Ti、约 5 天。让 12 位用户判断 200 张图的来源，平均判断精度为 $0.52\pm0.17$，接近随机猜测（0.5），说明在用户看来两者难以区分。这个实验支持了“预训练底座 + 轻量条件分支”的数据与算力效率。

消融实验提供了架构上的证据：把零卷积换成高斯初始化卷积后，性能降到与 ControlNet-lite 接近，说明随机初始化的新分支会破坏预训练特征；ControlNet-lite 在提示不足或无提示时明显变差，说明复用深层编码器的能力很重要。此外，训练开销的测量显示，加入 ControlNet 后的迭代成本只比原模型增加一小部分，这使得“个人设备上训练条件模型”成为可能。

### 6. 局限与影响

论文的局限首先体现在“一条件一模型”：每个空间条件都需要单独训练一个 ControlNet，不能用一个统一模型处理任意新条件，更换条件类型或换底座模型都需要重新训练。条件图通常由外部工具生成，条件提取器的误差、阈值和失败模式会直接传入生成过程；条件必须与目标图画幅像素对齐，也无法表达任意自由形式的指令，例如“把左边的椅子换成红色并保持其余部分不变”这种高层语义编辑。ControlNet 冻结了底座，所以底座的能力边界（文字渲染、复杂构图、世界知识和数据偏见）仍然是结果的上限；它能加结构控制，但不能凭空提升底座的语义理解。

在推理层面，控制强度、CFG 强度、提示词之间需要调参；控制太强会压过文本并产生伪影，无提示时还可能出现 CFG 引导抵消或过强的问题，论文的 CFG-RW 只是缓解方案之一。条件图质量、多条件冲突、不同 ControlNet 之间的一致性也需要人工处理。论文的评测也以定性结果和较小规模的用户研究为主，用户研究样本有限；对于“条件忠实度”这样的主观指标，不同任务、不同底座上的结论需要谨慎推广。

在影响上，ControlNet 把“冻结大模型 + 可训练适配分支 + 零初始化连接”变成了条件生成的重要范式，被大量后续工作扩展：在视频生成中加入运动/姿态控制，在 3D 生成中接深度/法线，在编辑工具中将边缘、姿态与文本组合；T2I-Adapter 等同步工作探索了更轻量的条件适配器。针对“参考图像”而不是“结构图”的需求，后续的 IP-Adapter 通过解耦交叉注意力把图像提示注入文本兼容的扩散模型，可与 ControlNet 叠加使用。ControlNet 的开源代码和预训练权重也促进了 AIGC 编辑工具生态的发展。这种可控性同时带来新的风险：更容易生成特定姿态、身份或场景的图像，可能被用于虚假信息、未经同意的人像编辑和风格模仿；模型的使用需要配合内容来源标注、授权和平台层面的治理。

### 7. 阅读路线与思考题

建议先读摘要与引言，明确“空间构图控制”和“小数据训练稳定性”两个动机；再读 3.1 节的通用公式与图 2，理解零卷积为什么保证初始恒等以及梯度如何传播；接着读 3.2 节，重点确认 Stable Diffusion 中复制的是哪些块（12 个编码块 + 1 个中间块）、零卷积接在 12 个跳连和 1 个中间块上、条件图如何经 4 层卷积编码到 64×64；然后读 3.3 节，注意 50% 空文本、扩散损失和“突然收敛”；再读 3.4 节的 CFG-RW 与多 ControlNet 组合。最后读第 4 节，对照表 1（用户排名）、表 2（ADE20K IoU）以及随后的 FID/CLIP 指标表，并查看附录中的训练参数。若想复现，先读 `lllyasviel/ControlNet` 的实现和 Hugging Face Diffusers 的训练示例；若想理解前置知识，回看 Latent Diffusion（arXiv:2112.10752）和 Classifier-Free Diffusion Guidance（arXiv:2207.12598）。

思考题：为什么 ControlNet 要锁定底座，而不是直接微调？只复制编码器和中间块、不复制解码器，对参数量和控制效果分别意味着什么？零卷积的权重和偏置都初始化为零，为什么不影响可训练性，且对可训练副本的梯度传播有什么影响？50% 的空文本训练与 CFG 在推理时的关系是什么？为什么无文本提示时把 ControlNet 条件同时加到 $\epsilon_{uc}$ 和 $\epsilon_c$ 会让 CFG 失效，而只加到 $\epsilon_c$ 又会过强？CFG-RW 的 $w_i=64/h_i$ 为什么与分辨率有关，它牺牲了什么？论文的 ADE20K IoU 只有 0.35，能否据此判断 ControlNet 的分割条件“效果差”？如果让你把 ControlNet 扩展到视频或 3D，需要把“空间条件对齐”改写成什么？IP-Adapter 与 ControlNet 的控制对象有什么本质区别？

## 扩展论文

- [Classifier-Free Diffusion Guidance (2207.12598)](https://arxiv.org/abs/2207.12598)
- [High-Resolution Image Synthesis with Latent Diffusion Models (2112.10752)](https://arxiv.org/abs/2112.10752)
- [SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations (2108.01073)](https://arxiv.org/abs/2108.01073)
- [IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models (2308.06721)](https://arxiv.org/abs/2308.06721)
- [T2I-Adapter: Learning Adapters to Dig out More Controllable Ability for Text-to-Image Diffusion Models (2302.08453)](https://arxiv.org/abs/2302.08453)

## 官方资源

- [官方代码：lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet)
- [官方训练文档](https://github.com/lllyasviel/ControlNet/blob/main/docs/train.md)
- [底座模型：Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)

## 学习仓库与补充资料

- [Hugging Face Diffusers：ControlNet](https://huggingface.co/docs/diffusers/using-diffusers/controlnet)
- [Hugging Face Diffusers：IP-Adapter](https://huggingface.co/docs/diffusers/using-diffusers/ip_adapter)
- [The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion)

## 读完要能回答

1. 为什么 ControlNet 要锁定 Stable Diffusion 的底座、只训练编码器副本和零卷积？直接微调或 LoRA 各有什么取舍？
2. 零卷积的权重和偏置初始化为 0，为什么仍能学习？第一个训练步里零卷积和可训练副本各自收到怎样的梯度？
3. ControlNet 为什么复制 12 个编码块加 1 个中间块，而不复制解码器？零卷积接在哪些位置？
4. CFG 的 beta 如何影响条件一致性和样本多样性？为什么无文本提示时需要 CFG-RW？
5. 训练时 50% 文本提示被替换为空串，对无提示推理有什么作用？
6. ControlNet、IP-Adapter、inpainting 与 img2img 分别适合什么编辑任务？各自需要什么输入？
7. 论文的 sudden convergence 是什么？它和零卷积的关系应如何理解？

## 机制实验（本地可跑）

在合成的 2D 四模式数据上训练小条件 DDPM（10% label dropout 得到 null 类），扫描 CFG 强度，比较条件准确率与到目标中心距离；再冻结去噪器，用零卷积控制分支拟合条件残差，检查初始化时输出严格等于底座、训练后误差下降。

## 真实任务（作品集）

用 Diffusers 在 fill50k 或自建的 1–5k 条件图上训练/微调 ControlNet（Canny 或 depth 条件），与 img2img、inpainting 比较条件一致性、视觉质量和耗时；再加载 IP-Adapter 做图像提示，测试它与文本提示、ControlNet 的组合，并记录失败案例。

## 完成标准

- [ ] 能推导 q(x_t|x_0) 与 epsilon 回归目标，并说清条件扩散的训练与采样数据流。
- [ ] 能解释 ControlNet 的锁定底座、可训练编码器副本、零卷积与 13 条连接的位置和初始化恒等性。
- [ ] 能用 CFG 公式解释条件强度、多样性以及无提示时的 CFG-RW，并区分控制信号与文本条件。
- [ ] 能区分 inpainting、img2img、ControlNet 与 IP-Adapter 分别控制什么，并选择合适的编辑流程。
- [ ] 能实现并验证本课的 2D 条件 DDPM、CFG 与零卷积实验，并诚实报告 toy 指标与论文结果的差异。

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：26 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance](../26-diffusion-models/README.md) · [下一站：28 · VQ-VAE、离散 token 与自回归视觉生成 →](../28-vq-autoregressive-generation/README.md)
