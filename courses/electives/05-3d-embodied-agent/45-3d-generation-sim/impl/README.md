# DreamFusion 最小实现：可微点云渲染与 toy SDS

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课不是复刻完整的 DreamFusion，而是实现它最核心的机制链条：**可微渲染 + 2D 先验打分 + SDS 梯度反传**。

## 1. 一句话理解

把三维点云用可微渲染器画成多张 2D 图像，再让一个 2D 图像先验判断“这些图该往哪个方向变”，梯度沿着渲染器一路传回点云，于是点云在没有任何三维标签的情况下慢慢长成目标形状。

## 2. 论文/方法是什么

原始论文 *DreamFusion: Text-to-3D using 2D Diffusion*（Poole 等，ICLR 2023）提出 Score Distillation Sampling（SDS）：

- 冻结一个预训练的 2D 文生图扩散模型（论文使用 Imagen）；
- 用一个可微的三维参数化（论文使用 mip-NeRF 360 风格的 NeRF）渲染随机视角；
- 对渲染图加噪，让 2D 扩散模型预测噪声；
- 把 $\hat\epsilon_\phi(x_t;y,t)-\epsilon$ 当作图像上的更新方向，停止它的梯度，只通过渲染器反传到三维参数；
- 反复迭代，使 2D 渲染图看起来越来越像文本提示对应的模型样本。

本课的 toy 保留了三件事：**可微渲染**、**噪声残差形式的 SDS**、**多视角共享的三维参数**。为了不训练或下载大型扩散模型，2D 先验换成了一个对 48 张训练视角图拟合的高斯混合模型（GMM）。GMM 有闭式去噪器，因此可以直接计算 $\hat\epsilon$，把 SDS 的梯度形式单独拿出来观察。

## 3. 为什么这样设计

### 3.1 为什么用 SDS 而不是直接比较图像

DreamFusion 没有“目标图像”。它只有文本提示和一个生成先验。扩散模型的噪声预测残差 $\hat\epsilon-\epsilon$ 提供了一个指向更高图像密度的更新方向；乘上渲染器雅可比 $\partial x/\partial\theta$，就能把这个方向翻译成三维参数上的更新。这样做不需要把梯度穿过扩散模型的 U-Net，也不需要可微的三维数据损失。

### 3.2 为什么玩具实验用 GMM 先验

真实 SDS 的难点之一是“先验的质量和稳定性”。本课先用一个可控的、闭式的 2D 先验验证机制本身：如果先验完全知道训练图像，SDS 能否仅凭噪声残差改善点云？这样可以把“扩散模型训练得好不好”和“SDS 梯度是否有效”这两个问题拆开。注意：GMM 的均值来自目标物体的训练视角，因此它是一个**带目标信息的 toy 先验**，不是文本条件先验；它适合验证机制，不适合当作 text-to-3D 的质量证据。

### 3.3 为什么用点云而不是 NeRF

点云的渲染器很短：每个点经过相机旋转、正交投影、高斯 splat，再归一化得到图像。它逐行可读，能展示 $\partial x/\partial\theta$ 如何从图像颜色、alpha、投影和颜色映射一路传回 $(N,3)$ 坐标。NeRF 的体渲染、mip-NeRF 360 的哈希网格、3DGS 的高斯光栅化都更复杂，但机制结构是相同的：**参数 $\to$ 可微渲染 $\to$ 图像 $\to$ 先验损失 $\to$ 参数**。

## 4. 数据流与张量形状

设点云点数 $N=128$，图像尺寸 $H=W=24$，批量视角数 $B=8$。

```text
gt_points (128,3)
  └─ render_views (48 视角) → train_targets (48,3,24,24) → ×2-1 → reshape
                                   └─ prior_modes (48,1728)  # GMM 均值

points (128,3)  [可学习参数]
  ├─ point_colors → colors (128,3)          # sigmoid(points)
  ├─ view_rotation(az, el) → cam (128,3)    # 点乘 3x3
  ├─ xy = cam[:, :2] → (128,2)              # 正交投影
  └─ splat 到 pixel_grid (576,2)
       delta (128,576,2) → kernel (128,576)
       weights = kernel * depth_weight (128,576)
       mass (576,) → color (576,3), alpha (576,)
       image (3,24,24)
  batch: rendered (8,3,24,24) → normalized (8,3,24,24) ∈ [-1,1]
       → 加噪 (8,3,24,24) → GMM 去噪器 → epsilon_hat (8,3,24,24)
       → sds_surrogate 标量 → backward → 更新 points
```

直接监督分支则在相同的 `rendered (8,3,24,24)` 上计算 `image_mse(rendered, train_targets[index])`。

评估时另取 12 个方位角偏移后的相机视角，输出 `eval_targets (12,3,24,24)`，计算图像 MSE、PSNR 和点云 Chamfer 距离。Chamfer 定义为

$$
\mathrm{CD}(A,B)=\frac{1}{|A|}\sum_{a\in A}\min_{b\in B}\|a-b\|_2+\frac{1}{|B|}\sum_{b\in B}\min_{a\in A}\|a-b\|_2.
$$

它是几何指标，和图像 MSE 互补：图像 MSE 可能被颜色和 splat 平滑性影响，Chamfer 直接看三维点有没有落到目标椭球表面。

## 5. 核心函数（是什么 / 为什么 / 怎么做）

### 5.1 `fibonacci_sphere(n)`

- **是什么**：在单位球面上均匀采样 $n$ 个点。
- **为什么**：需要一个没有明显聚簇的初始点云和评估几何；均匀分布能避免优化被局部密度差异主导。
- **怎么做**：把下标映射到等间距的 $z$ 层，用黄金角螺旋生成层内方位角，再返回 $(n,3)$。

### 5.2 `view_rotation(azimuth, elevation)`

- **是什么**：由方位角和俯仰角构造 $3\times3$ 旋转矩阵。
- **为什么**：多视角渲染需要把世界坐标下的点旋转到当前相机坐标。
- **怎么做**：先绕 $y$ 轴转方位角，再绕 $x$ 轴转俯仰角，返回 `rotate_x @ rotate_y`。

### 5.3 `render_pointcloud(...)` / `render_views(...)`

- **是什么**：把 $(N,3)$ 点云渲染成 $(3,H,W)$ 图像，`render_views` 对多个视角循环堆叠成 $(V,3,H,W)$。
- **为什么**：这是可微的 $g(\theta)$；SDS 和直接监督的梯度都必须穿过它。
- **怎么做**：点乘旋转矩阵 → 取前两维 → 与像素中心求高斯核 → 加深度权重 → 归一化得颜色、覆盖度得 alpha → 黑底成像。

### 5.4 `chamfer_distance(a, b)`

- **是什么**：对称 Chamfer 距离。
- **为什么**：图像空间指标不能完全代表几何质量，需要一个三维点集的距离。
- **怎么做**：用 `torch.cdist` 得到 $(N,M)$ 距离矩阵，两个方向分别取最近距离均值后相加。

### 5.5 `make_schedule(n_t)`

- **是什么**：生成 $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$ 的累积噪声表。
- **为什么**：SDS 的加噪需要与扩散模型训练时一致的噪声水平。
- **怎么做**：线性生成 $\beta_t$，计算 `1 - beta` 后 `torch.cumprod`。

### 5.6 `gmm_denoiser(...)`

- **是什么**：GMM 先验的闭式噪声预测器，输入加噪图与时间步，输出 $\hat\epsilon$。
- **为什么**：把 SDS 需要的 $\hat\epsilon$ 变得可计算；无需训练或下载网络。
- **怎么做**：对每个分量计算后验混合权重，再解析地求出 $\mathbb{E}[x_0\mid x_t]$，最后用 $\hat\epsilon=(x_t-\sqrt{\bar\alpha_t}\,\mathbb{E}[x_0\mid x_t])/\sqrt{1-\bar\alpha_t}$ 返回。

### 5.7 `sds_surrogate(...)`

- **是什么**：SDS 的代理损失，返回一个标量，但其梯度等于 $w(t)(\hat\epsilon-\epsilon)\partial x/\partial\theta$ 的批量平均。
- **为什么**：让 PyTorch 自动微分自动完成“残差 × 渲染器雅可比”。
- **怎么做**：随机采 $t$、$\epsilon$；构造 $x_t$；调用 GMM 去噪器；`(epsilon_hat - eps).detach()`；返回 `mean((1-alpha_bar_t) * target * rendered)`。

### 5.8 `image_mse(...)`

- **是什么**：逐元素图像均方误差。
- **为什么**：直接监督基线和评估都需要一个简单、可比的图像损失。
- **怎么做**：`torch.nn.functional.mse_loss`。

## 6. 实验设置与真实结果

- 设备：默认自动选择 CUDA（本机 RTX 5090）；也验证了 CPU-only（`CUDA_VISIBLE_DEVICES=-1`），耗时约 10.6 秒。
- 随机种子：`seed=2023`，直接监督与 SDS 各用独立 `torch.Generator`。
- 点云参数：$128\times3=384$ 个可学习浮点数；先验：48 个 $3\times24\times24$ 的 GMM 均值（$48\times1728$ 个数）；噪声步数 100；先验标准差 0.05。
- 直接监督：250 steps，batch 8，Adam lr 0.01；SDS：400 steps，batch 8，Adam lr 0.003。
- 评估：12 个训练视角偏移后的相机，报告图像 MSE、PSNR（峰值 1.0）和 Chamfer。

默认设备（CUDA）的真实输出见 [results.md](results.md)，主要指标：

| 阶段 | image_mse | PSNR | Chamfer |
|---|---:|---:|---:|
| 初始单位球 | 0.01614 | 17.92 dB | 0.3733 |
| 直接图像监督 | 0.00159 | 27.99 dB | 0.0723 |
| toy SDS（GMM 先验） | 0.01008 | 19.96 dB | 0.3274 |

CPU-only 复跑（数值因设备随机流不同略有差异）：初始 Chamfer 0.3733；直接监督 0.0737 / 0.00136 / 28.66 dB；SDS 0.3317 / 0.00978 / 20.10 dB；总耗时约 10.6 秒。

**怎么读这组结果。** 直接监督拥有目标像素，因此把几何压到 Chamfer 0.07、PSNR 28 dB 是合理的；SDS 不比较目标像素，只用先验的噪声残差，仍然把 Chamfer 从 0.373 降到 0.327、把图像 MSE 从 0.016 降到 0.010，说明强可微渲染与 score 方向确实能把图像空间信号转为三维更新。但 SDS 仍远弱于直接监督，这是 toy 先验太窄、没有文本条件/CFG/3D 正则、以及点云表示缺少表面约束共同造成的；不能把它当作 DreamFusion 的复现，也不能与论文的 CLIP R-Precision 数字比较。

## 7. 与原论文/完整实现的差异

| 项目 | 原论文 | 本实现 |
|---|---|---|
| 三维表示 | mip-NeRF 360 风格 NeRF，密度 + albedo | 显式点云 + 位置决定的颜色 |
| 2D 先验 | 冻结的 Imagen 文生图扩散模型 | 48 个训练视角图像构成的 GMM，闭式去噪器 |
| 文本条件 | 文本提示 + view-dependent prompting | 无文本条件 |
| SDS 实现 | 停止 $\hat\epsilon-\epsilon$ 梯度，CFG，时间权重 | 同样停止梯度，使用 $w(t)=1-\bar\alpha_t$，无 CFG |
| 视角 | 随机相机、视场、方位和俯仰 | 固定曲线上 48 个训练视角 + 12 个偏移评估视角 |
| 额外监督 | 光照渲染、无纹理渲染、法线/密度正则、固定包围球 | 无光照、无正则 |
| 输出 | 可渲染 NeRF、重打光、marching cubes 网格 | 点云，仅渲染和 Chamfer |
| 评测 | CLIP R-Precision、人类研究、消融 | 代理图像 MSE/PSNR、点云 Chamfer |
| 规模 | 上万次迭代、TPU、64×64 图像 | CPU/GPU 数十秒、24×24 图像、128 点 |

最重要的一条差异是：GMM 先验的均值直接来自目标物体的训练视角图像，所以它是“带目标信息的先验”，而 DreamFusion 的 Imagen 只看到文本、从未见过目标三维物体。本实现的目的只是把 SDS 的梯度形式做成可运行、可检查的最小例子；真正要复现论文，需要冻结的文本条件扩散模型、NeRF（或 3DGS）渲染器、随机相机、光照与正则以及上万次迭代。

## 8. 读后自测

1. 为什么 SDS 梯度中可以把 $\hat\epsilon-\epsilon$ 停止梯度？如果反传 U-Net，计算和梯度会有什么变化？
2. `render_pointcloud` 的梯度如何从图像像素一路传到点云 $(N,3)$？链式法则中经过哪些操作？
3. GMM 去噪器为什么要先算后验混合权重、再算 $\mathbb{E}[x_0\mid x_t]$？如果只有一个高斯分量，公式会退化成什么？
4. Chamfer 距离和图像 MSE 分别衡量什么？为什么两者可能给出不同的优化结论？
5. 本 toy 的 SDS 为什么明显弱于直接监督？列出至少三个原因。
6. 如果把点云换成 NeRF 或 3DGS，$\partial x/\partial\theta$ 和优化稳定性会怎样变化？
7. 本实验的 GMM 先验使用了目标物体的训练视角，这是否让“SDS 无需目标视图”的说法失效？应该如何诚实描述这个 toy？

## 9. 运行命令

从仓库根目录：

```bash
.venv/Scripts/python.exe courses/electives/05-3d-embodied-agent/45-3d-generation-sim/impl/run.py
```

只跑 CPU（隐藏 GPU）：

```bash
CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe courses/electives/05-3d-embodied-agent/45-3d-generation-sim/impl/run.py
```

依赖只有 `torch` 和 Python 标准库；不访问网络、不下载数据或权重。
