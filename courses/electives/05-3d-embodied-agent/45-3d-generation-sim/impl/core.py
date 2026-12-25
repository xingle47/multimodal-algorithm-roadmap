"""DreamFusion 的 toy 机制实验：可微点云渲染器 + GMM 2D 先验 + SDS。

只依赖 torch 和 Python 标准库，全部在 CPU 上运行，不下载数据或权重。
这里的 2D 先验是对目标训练视角图像拟合的高斯混合模型（GMM），它有一个
解析的去噪器，用来把 SDS 的梯度机制从神经扩散模型的训练中隔离出来。
"""

from __future__ import annotations  # 允许类型注解延迟求值，便于表达可选参数
import math  # 导入 cos/sin/sqrt/pi，用于相机旋转和球面采样
import torch  # 导入 PyTorch 主包
import torch.nn.functional as F  # 导入函数式接口，例如 mse_loss


def fibonacci_sphere(n: int) -> torch.Tensor:  # 在单位球面上均匀采样 n 个点
    index = torch.arange(n, dtype=torch.float32)  # 0,1,...,n-1 的浮点下标
    z = 1.0 - 2.0 * (index + 0.5) / n  # 把下标映射到 z 轴上的等距层，保证球面均匀
    radius = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))  # 每层圆环半径，clamp 防止数值误差出负数
    azimuth = index * (math.pi * (3.0 - math.sqrt(5.0)))  # 黄金角螺旋，避免点聚成一条线
    x = radius * torch.cos(azimuth)  # 圆环上的 x 坐标
    y = radius * torch.sin(azimuth)  # 圆环上的 y 坐标
    return torch.stack([x, y, z], dim=-1)  # 形状 (n,3)，作为初始/目标点云


def view_rotation(azimuth: float, elevation: float) -> torch.Tensor:  # 生成相机视角的 3x3 旋转矩阵
    ca = math.cos(azimuth)  # 方位角余弦
    sa = math.sin(azimuth)  # 方位角正弦
    ce = math.cos(elevation)  # 俯仰角余弦
    se = math.sin(elevation)  # 俯仰角正弦
    rotate_y = torch.tensor(  # 绕 y 轴的方位角旋转
        [[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]],  # 3x3 旋转矩阵
        dtype=torch.float32,  # 使用 float32，和点云保持一致
    )  # 结束 rotate_y
    rotate_x = torch.tensor(  # 绕 x 轴的俯仰角旋转
        [[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]],  # 3x3 旋转矩阵
        dtype=torch.float32,  # 使用 float32，和点云保持一致
    )  # 结束 rotate_x
    return rotate_x @ rotate_y  # 先方位角再俯仰角，返回 (3,3)


def make_pixel_grid(height: int, width: int) -> torch.Tensor:  # 生成所有像素中心的 2D 坐标
    y = torch.linspace(-1.0 + 1.0 / height, 1.0 - 1.0 / height, height)  # 行坐标中心，范围 (-1,1)
    x = torch.linspace(-1.0 + 1.0 / width, 1.0 - 1.0 / width, width)  # 列坐标中心，范围 (-1,1)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")  # 笛卡尔积得到 (H,W) 两个坐标矩阵
    return torch.stack([grid_x, grid_y], dim=-1).reshape(height * width, 2)  # 合并并展平成 (H*W,2)


def point_colors(points: torch.Tensor) -> torch.Tensor:  # 把 3D 位置映射成 RGB 颜色，让几何可辨识
    return torch.sigmoid(points)  # 每个分量压缩到 (0,1)，颜色随位置变化


def render_pointcloud(  # 把点云可微地渲染成一张图
    points: torch.Tensor,  # (N,3) 点坐标
    azimuth: float,  # 相机方位角
    elevation: float,  # 相机俯仰角
    pixel_grid: torch.Tensor,  # (P,2) 像素中心坐标
    height: int,  # 图像高度
    width: int,  # 图像宽度
    sigma: float = 0.075,  # 高斯核带宽，控制每个点的屏幕半径
) -> torch.Tensor:  # 返回 (3,H,W) 图像，数值范围 [0,1]
    rotation = view_rotation(azimuth, elevation).to(points.device)  # 当前视角旋转矩阵 (3,3)
    cam = points @ rotation.T  # 将点旋转到相机坐标系，形状 (N,3)
    xy = cam[:, :2]  # 正交投影只保留 x,y，形状 (N,2)
    delta = xy[:, None, :] - pixel_grid[None, :, :]  # (N,P,2)，每个点到每个像素的位移
    kernel = torch.exp(-(delta ** 2).sum(dim=-1) / (2.0 * sigma * sigma))  # (N,P) 高斯 splat 权重
    depth_weight = torch.exp(-0.5 * cam[:, 2])  # (N,) 越靠近相机的点权重越大，软遮挡
    weights = kernel * depth_weight[:, None]  # (N,P)，组合屏幕距离与深度
    mass = weights.sum(dim=0)  # (P,) 每个像素收到的总权重
    colors = point_colors(points)  # (N,3) 每个点的颜色
    color = (weights.T @ colors) / (mass[:, None] + 1e-6)  # (P,3) 权重归一化后的颜色
    alpha = 1.0 - torch.exp(-mass)  # (P,) 覆盖度，空像素接近 0，被点覆盖的像素接近 1
    image = color * alpha[:, None]  # 颜色乘覆盖度，黑色背景
    return image.reshape(height, width, 3).permute(2, 0, 1)  # 返回 (3,H,W) 便于卷积分支使用


def render_views(  # 批量渲染多个视角
    points: torch.Tensor,  # (N,3) 点坐标
    azimuths: torch.Tensor,  # (V,) 每个视角的方位角
    elevations: torch.Tensor,  # (V,) 每个视角的俯仰角
    pixel_grid: torch.Tensor,  # (P,2) 像素中心坐标
    height: int,  # 图像高度
    width: int,  # 图像宽度
    sigma: float = 0.075,  # 高斯核带宽
) -> torch.Tensor:  # 返回 (V,3,H,W) 渲染结果
    images = [  # 列表推导式逐个视角渲染
        render_pointcloud(points, float(az), float(el), pixel_grid, height, width, sigma)  # 单个视角
        for az, el in zip(azimuths, elevations)  # 把方位角与俯仰角配对
    ]  # 结束列表
    return torch.stack(images, dim=0)  # 堆成 (V,3,H,W)，V 是视角数


def chamfer_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:  # 对称 Chamfer 距离，衡量点云几何差异
    dist = torch.cdist(a, b)  # (N,M) 两两点云欧氏距离
    forward = dist.min(dim=1).values.mean()  # 每个 a 点到 b 的最近距离再取平均
    backward = dist.min(dim=0).values.mean()  # 每个 b 点到 a 的最近距离再取平均
    return forward + backward  # 两个方向之和，单位是场景坐标


def make_schedule(n_t: int, beta_start: float = 1e-4, beta_end: float = 0.08) -> torch.Tensor:  # 构造 DDPM 噪声表
    betas = torch.linspace(beta_start, beta_end, n_t)  # 线性增长的噪声强度 beta_t
    alphas = 1.0 - betas  # 单步保留系数 alpha_t = 1 - beta_t
    return torch.cumprod(alphas, dim=0)  # 返回 alpha_bar_t = prod_{s<=t} alpha_s，形状 (T,)


def gmm_denoiser(  # GMM 先验的闭式噪声预测器，相当于一个解析扩散模型
    noisy: torch.Tensor,  # (B,3,H,W) 加噪图像，数值在 [-1,1]
    step: torch.Tensor,  # (B,) 每个样本的噪声步
    modes: torch.Tensor,  # (K,D) 先验分量的均值，D=3*H*W
    alpha_bar: torch.Tensor,  # (T,) 累积噪声系数
    prior_std: float = 0.05,  # 每个高斯分量的各向同性标准差
) -> torch.Tensor:  # 返回 (B,3,H,W) 的噪声预测 epsilon_hat
    batch = noisy.shape[0]  # batch 大小
    dim = modes.shape[1]  # 展平后的图像维度 D
    flat = noisy.reshape(batch, dim)  # (B,D)，把图像展平
    a = alpha_bar[step].view(batch, 1)  # (B,1)，每个样本的 alpha_bar_t
    sqrt_a = torch.sqrt(a)  # (B,1)，开方后的 alpha_bar_t
    variance = prior_std * prior_std  # 标量 sigma^2
    v = (1.0 - a) + a * variance  # (B,1)，后验分布的方差
    centered = flat[:, None, :] - sqrt_a[:, None, :] * modes[None, :, :]  # (B,K,D) 到各均值的偏移
    logits = -0.5 * (centered * centered).sum(dim=-1) / v  # (B,K)，各分量的后验权重 logit
    resp = torch.softmax(logits, dim=-1)  # (B,K)，后验混合系数
    mean = torch.einsum("bk,kd->bd", resp, modes)  # (B,D)，加权均值
    mean = mean + (sqrt_a * variance / v) * (flat - sqrt_a * mean)  # (B,D)，后验均值的闭式修正
    eps = (flat - sqrt_a * mean) / torch.sqrt(1.0 - a)  # 噪声预测公式：epsilon_hat = (x_t - sqrt(alpha_bar) E[x0|x_t]) / sqrt(1-alpha_bar)
    return eps.reshape(noisy.shape)  # 还原成 (B,3,H,W)


def sds_surrogate(  # DreamFusion 的 score distillation sampling 代理损失
    rendered: torch.Tensor,  # (B,3,H,W) 当前参数渲染出的图，归一化到 [-1,1]
    modes: torch.Tensor,  # (K,D) 先验分量的均值
    alpha_bar: torch.Tensor,  # (T,) 累积噪声系数
    prior_std: float = 0.05,  # 先验分量的标准差
    generator: torch.Generator | None = None,  # 可选随机数生成器，固定 seed 用
) -> torch.Tensor:  # 返回标量，其梯度就是 SDS 梯度
    batch = rendered.shape[0]  # batch 大小
    n_t = alpha_bar.shape[0]  # 噪声步总数
    step = torch.randint(0, n_t, (batch,), generator=generator, device=rendered.device)  # 随机采噪声步
    noise = torch.randn(rendered.shape, generator=generator, device=rendered.device)  # 随机高斯噪声 epsilon
    a = alpha_bar[step].view(batch, 1, 1, 1)  # (B,1,1,1)，便于广播
    noisy = torch.sqrt(a) * rendered + torch.sqrt(1.0 - a) * noise  # 前向加噪，形状 (B,3,H,W)
    predicted = gmm_denoiser(noisy, step, modes, alpha_bar, prior_std)  # 估计噪声 epsilon_hat
    weight = 1.0 - a  # w(t)=1-alpha_bar_t，噪声越大权重越高
    target = (predicted - noise).detach()  # 把 (epsilon_hat - epsilon) 当常数，阻断通到先验的梯度
    surrogate = (weight * target * rendered).mean()  # 代理损失；对 rendered 求导得到 w(t)(epsilon_hat-epsilon)
    return surrogate  # 反向传播即可把 SDS 梯度传给点云与渲染器


def image_mse(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:  # 图像重建 MSE，衡量多视角相似度
    return F.mse_loss(predicted, target)  # 两张 (V,3,H,W) 的逐元素均方误差
