"""DreamFusion 的离线 PyTorch 参考实现。

本文件与 impl/core.py 同源，但去掉了批量视角、评估和训练循环，便于单独阅读
“可微点云渲染 -> GMM 2D 先验 -> SDS 梯度”这条主链路。它不依赖网络、数据或
预训练权重；只作为代码阅读参考，实际实验请运行 impl/run.py。
"""

import math  # 用于相机旋转与球面采样
import torch  # 唯一的第三方依赖


def fibonacci_sphere(n: int) -> torch.Tensor:
    """在单位球面上均匀采样 n 个点，返回 (n,3)。"""
    index = torch.arange(n, dtype=torch.float32)
    z = 1.0 - 2.0 * (index + 0.5) / n
    radius = torch.sqrt(torch.clamp(1.0 - z * z, min=0.0))
    azimuth = index * (math.pi * (3.0 - math.sqrt(5.0)))
    x = radius * torch.cos(azimuth)
    y = radius * torch.sin(azimuth)
    return torch.stack([x, y, z], dim=-1)


def render_pointcloud(
    points: torch.Tensor,
    azimuth: float,
    elevation: float,
    pixel_grid: torch.Tensor,
    height: int,
    width: int,
    sigma: float = 0.075,
) -> torch.Tensor:
    """把 (N,3) 点云渲染成 (3,H,W) 图像；整条链路对 points 可微。"""
    ca, sa = math.cos(azimuth), math.sin(azimuth)
    ce, se = math.cos(elevation), math.sin(elevation)
    rotate_y = torch.tensor([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], device=points.device)
    rotate_x = torch.tensor([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]], device=points.device)
    cam = points @ (rotate_x @ rotate_y).T
    xy = cam[:, :2]
    delta = xy[:, None, :] - pixel_grid[None, :, :]
    kernel = torch.exp(-(delta ** 2).sum(dim=-1) / (2.0 * sigma * sigma))
    depth_weight = torch.exp(-0.5 * cam[:, 2])
    weights = kernel * depth_weight[:, None]
    mass = weights.sum(dim=0)
    colors = torch.sigmoid(points)
    color = (weights.T @ colors) / (mass[:, None] + 1e-6)
    alpha = 1.0 - torch.exp(-mass)
    image = color * alpha[:, None]
    return image.reshape(height, width, 3).permute(2, 0, 1)


def make_alpha_bar(n_t: int) -> torch.Tensor:
    """构造累积噪声表 alpha_bar_t，返回 (T,)。"""
    betas = torch.linspace(1e-4, 0.08, n_t)
    return torch.cumprod(1.0 - betas, dim=0)


def gmm_denoiser(
    noisy: torch.Tensor,
    step: torch.Tensor,
    modes: torch.Tensor,
    alpha_bar: torch.Tensor,
    prior_std: float = 0.05,
) -> torch.Tensor:
    """GMM 先验的闭式噪声预测器，返回 epsilon_hat。

    modes: (K,D)，D = 3*H*W，图像先归一化到 [-1,1] 后展平。
    """
    batch, dim = noisy.shape[0], modes.shape[1]
    flat = noisy.reshape(batch, dim)
    a = alpha_bar[step].view(batch, 1)
    sqrt_a = torch.sqrt(a)
    variance = prior_std * prior_std
    v = (1.0 - a) + a * variance
    centered = flat[:, None, :] - sqrt_a[:, None, :] * modes[None, :, :]
    logits = -0.5 * (centered * centered).sum(dim=-1) / v
    resp = torch.softmax(logits, dim=-1)
    mean = torch.einsum("bk,kd->bd", resp, modes)
    mean = mean + (sqrt_a * variance / v) * (flat - sqrt_a * mean)
    eps = (flat - sqrt_a * mean) / torch.sqrt(1.0 - a)
    return eps.reshape(noisy.shape)


def sds_loss(
    rendered: torch.Tensor,
    modes: torch.Tensor,
    alpha_bar: torch.Tensor,
    prior_std: float = 0.05,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """DreamFusion 的 SDS 代理损失。

    返回标量；其梯度是 E[w(t)(epsilon_hat - epsilon) * d rendered / d theta]。
    关键点：噪声残差 epsilon_hat - epsilon 必须 detach，梯度只穿过 rendered。
    """
    batch = rendered.shape[0]
    n_t = alpha_bar.shape[0]
    step = torch.randint(0, n_t, (batch,), generator=generator, device=rendered.device)
    noise = torch.randn(rendered.shape, generator=generator, device=rendered.device)
    a = alpha_bar[step].view(batch, 1, 1, 1)
    noisy = torch.sqrt(a) * rendered + torch.sqrt(1.0 - a) * noise
    predicted = gmm_denoiser(noisy, step, modes, alpha_bar, prior_std)
    target = (predicted - noise).detach()
    return ((1.0 - a) * target * rendered).mean()


def chamfer_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """对称 Chamfer 距离，衡量两个点云的几何差异。"""
    distance = torch.cdist(a, b)
    return distance.min(dim=1).values.mean() + distance.min(dim=0).values.mean()


if __name__ == "__main__":
    # 最小形状自检：不做训练，只确认渲染和 SDS 的梯度链路可以建立。
    torch.manual_seed(0)
    height = width = 24
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1 + 1 / height, 1 - 1 / height, height),
        torch.linspace(-1 + 1 / width, 1 - 1 / width, width),
        indexing="ij",
    )
    grid = torch.stack([grid_x, grid_y], dim=-1).reshape(height * width, 2)
    points = torch.nn.Parameter(fibonacci_sphere(64))
    image = render_pointcloud(points, 0.3, 0.2, grid, height, width)
    modes = torch.randn(8, 3 * height * width)
    alpha_bar = make_alpha_bar(100)
    generator = torch.Generator().manual_seed(0)
    loss = sds_loss(image * 2 - 1, modes, alpha_bar, generator=generator)
    loss.backward()
    print("image_shape=", tuple(image.shape), "sds_loss=", float(loss.detach()), "grad_norm=", float(points.grad.detach().norm()))
