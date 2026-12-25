# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""3D 视觉机制实验：最小 NeRF 体积渲染与点云置换不变池化。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import math  # 相机角度使用 pi
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 导入函数式接口


def look_at(eye: torch.Tensor, target: torch.Tensor, up: torch.Tensor) -> torch.Tensor:  # 构造相机到世界的 c2w
    """返回 4x4 矩阵，列依次是相机 right、down、forward 与世界坐标。"""  # 函数说明
    forward = F.normalize(target - eye, dim=-1)  # 相机前向
    right = F.normalize(torch.cross(forward, up, dim=-1), dim=-1)  # 相机右向
    down = torch.cross(forward, right, dim=-1)  # 相机下向
    rotation = torch.stack([right, down, forward], dim=1)  # (3,3) 旋转
    c2w = torch.eye(4, device=eye.device)  # 4x4 齐次矩阵
    c2w[:3, :3] = rotation  # 写入旋转
    c2w[:3, 3] = eye  # 写入平移
    return c2w  # 返回外参


def get_rays(height: int, width: int, focal: float, c2w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 生成像素射线
    """相机坐标下的像素方向经 c2w 旋转到世界坐标，原点为相机中心。"""  # 函数说明
    device = c2w.device  # 设备
    xs = torch.arange(width, device=device, dtype=torch.float32)  # 列坐标
    ys = torch.arange(height, device=device, dtype=torch.float32)  # 行坐标
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")  # (H,W)
    x = (grid_x - (width - 1) / 2.0) / focal  # 归一化 x
    y = (grid_y - (height - 1) / 2.0) / focal  # 归一化 y
    dirs = torch.stack([x, y, torch.ones_like(x)], dim=-1)  # (H,W,3) 相机坐标方向
    dirs = dirs @ c2w[:3, :3].t()  # 旋转到世界坐标
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)  # 单位化
    rays_o = c2w[:3, 3].expand(height, width, 3).reshape(-1, 3)  # (H*W,3) 相机中心
    rays_d = dirs.reshape(-1, 3)  # (H*W,3)
    return rays_o, rays_d  # 返回射线


def sphere_scene(rays_o: torch.Tensor, rays_d: torch.Tensor, radius: float = 1.0, near: float = 1.5, far: float = 4.5) -> tuple[torch.Tensor, torch.Tensor]:  # 解析球体场景
    """对每条射线求球面交点，返回颜色和命中 mask，作为 NeRF 的合成监督。"""  # 函数说明
    a = (rays_d * rays_d).sum(dim=-1)  # 二次项
    b = 2.0 * (rays_o * rays_d).sum(dim=-1)  # 一次项
    c = (rays_o * rays_o).sum(dim=-1) - radius * radius  # 常数项
    disc = b * b - 4.0 * a * c  # 判别式
    hit = disc > 0.0  # 是否相交
    sqrt_disc = torch.sqrt(disc.clamp_min(0.0))  # 交点距离
    t0 = (-b - sqrt_disc) / (2.0 * a + 1e-10)  # 近交点
    t1 = (-b + sqrt_disc) / (2.0 * a + 1e-10)  # 远交点
    t = torch.where(t0 > near, t0, t1)  # 取进入球体的交点
    t = torch.where(hit, t.clamp(near, far), torch.full_like(t, far))  # 未命中放到 far
    points = rays_o + rays_d * t.unsqueeze(-1)  # (B,3) 表面点
    normals = points / (points.norm(dim=-1, keepdim=True) + 1e-8)  # 球面法线
    light = F.normalize(torch.tensor([1.0, 1.0, 1.0], device=rays_o.device), dim=0)  # 光源方向
    diffuse = (normals * light).sum(dim=-1).clamp_min(0.0)  # 漫反射系数
    sphere_color = torch.stack([0.8 * (0.2 + 0.8 * diffuse), 0.4 * (0.2 + 0.8 * diffuse), 0.2 * (0.2 + 0.8 * diffuse)], dim=-1)  # 球面颜色
    background = torch.tensor([0.05, 0.05, 0.1], device=rays_o.device).expand_as(sphere_color)  # 背景颜色
    color = torch.where(hit.unsqueeze(-1), sphere_color, background)  # 命中用球色否则背景
    return color, hit  # 返回颜色与命中


def positional_encoding(x: torch.Tensor, levels: int) -> torch.Tensor:  # 正弦位置编码
    """把坐标映射到多频 sin/cos，帮助 MLP 表达高频几何。"""  # 函数说明
    encoded = [x]  # 保留原始坐标
    for level in range(levels):  # 逐频率
        freq = 2.0 ** level  # 频率
        encoded.append(torch.sin(freq * x))  # sin 编码
        encoded.append(torch.cos(freq * x))  # cos 编码
    return torch.cat(encoded, dim=-1)  # 拼接编码


class NeRF(nn.Module):  # 最小 NeRF MLP
    """位置编码 -> 密度与特征，拼接方向编码后输出 RGB。"""  # 类说明
    def __init__(self, pos_levels: int = 6, dir_levels: int = 4, hidden: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.pos_levels = pos_levels  # 位置编码频率数
        self.dir_levels = dir_levels  # 方向编码频率数
        pos_dim = 3 + 6 * pos_levels  # 位置编码维度
        dir_dim = 3 + 6 * dir_levels  # 方向编码维度
        self.trunk = nn.Sequential(nn.Linear(pos_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())  # 共享主干
        self.density_head = nn.Linear(hidden, 1)  # 密度头 (B,N,1)
        self.feature_head = nn.Linear(hidden, hidden // 2)  # 颜色特征 (B,N,H/2)
        self.color_head = nn.Sequential(nn.Linear(hidden // 2 + dir_dim, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 3))  # 颜色头
    def forward(self, points: torch.Tensor, directions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 前向
        encoded_points = positional_encoding(points, self.pos_levels)  # 位置编码
        hidden = self.trunk(encoded_points)  # 主干特征
        density = F.softplus(self.density_head(hidden)).squeeze(-1)  # 非负密度 (B,N)
        encoded_dirs = positional_encoding(directions, self.dir_levels)  # 方向编码
        color_input = torch.cat([self.feature_head(hidden), encoded_dirs], dim=-1)  # 拼特征与方向
        color = torch.sigmoid(self.color_head(color_input))  # RGB (B,N,3)
        return density, color  # 返回密度与颜色


def sample_along_rays(rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float, n_samples: int, perturb: bool = True, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # 沿射线采样
    """分层均匀采样，训练时加抖动。"""  # 函数说明
    device = rays_o.device  # 设备
    t_vals = torch.linspace(near, far, n_samples, device=device).expand(rays_o.size(0), n_samples)  # (B,N) 均匀
    if perturb:  # 训练时抖动
        deltas = torch.zeros_like(t_vals)  # 间隔
        deltas[:, 1:] = t_vals[:, 1:] - t_vals[:, :-1]  # 相邻间隔
        jitter = torch.rand(t_vals.shape, generator=generator, device=device) * deltas  # 抖动
        t_vals = t_vals + jitter  # 抖动后的 t
    points = rays_o[:, None, :] + rays_d[:, None, :] * t_vals.unsqueeze(-1)  # (B,N,3)
    return points, t_vals  # 返回采样点与 t


def volume_render(density: torch.Tensor, rgb: torch.Tensor, t_vals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 体积渲染
    """alpha = 1-exp(-sigma*delta)，T_i = prod_{j<i}(1-alpha_j)，颜色为权重加权和。"""  # 函数说明
    deltas = torch.cat([t_vals[:, 1:] - t_vals[:, :-1], torch.full_like(t_vals[:, :1], 1e10)], dim=1)  # 最后一段取大间隔
    alpha = 1.0 - torch.exp(-F.relu(density) * deltas)  # (B,N) 不透明度
    transmittance = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=1), dim=1)[:, :-1]  # T_i
    weights = alpha * transmittance  # (B,N) 权重
    color = (weights.unsqueeze(-1) * rgb).sum(dim=1)  # (B,3) 累积颜色
    depth = (weights * t_vals).sum(dim=1)  # (B,) 期望深度
    return color, weights, depth  # 返回颜色、权重、深度


def render_rays(model: NeRF, rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float, n_samples: int, perturb: bool = False, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 渲染给定射线
    """内部完成采样、MLP 与体积渲染。"""  # 函数说明
    points, t_vals = sample_along_rays(rays_o, rays_d, near, far, n_samples, perturb=perturb, generator=generator)  # (B,N,3),(B,N)
    directions = rays_d[:, None, :].expand_as(points)  # 每个采样点用同一条射线方向
    density, rgb = model(points, directions)  # (B,N),(B,N,3)
    return volume_render(density, rgb, t_vals)  # 返回渲染结果


def make_camera_views(n_views: int, image_size: int, focal: float, radius: float = 3.0, seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:  # 环绕相机
    """在半径 radius 的圆周上放置相机，返回每视角的 rays_o、rays_d 和解析颜色。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定视角相位
    phase = float(torch.randint(0, 1000, (1,), generator=generator)) / 1000.0  # 初始相位
    views = []  # 保存视角数据
    up = torch.tensor([0.0, 1.0, 0.0])  # 世界上方向
    for k in range(n_views):  # 逐视角
        angle = 2.0 * math.pi * (k + phase) / n_views  # 方位角
        eye = torch.tensor([radius * math.cos(angle), 0.6, radius * math.sin(angle)])  # 相机位置
        c2w = look_at(eye, torch.zeros(3), up)  # 看向原点
        rays_o, rays_d = get_rays(image_size, image_size, focal, c2w)  # 像素射线
        colors, _ = sphere_scene(rays_o, rays_d)  # 解析目标颜色
        views.append((rays_o, rays_d, colors))  # 记录视角
    return views  # 返回列表


def train_nerf(model: NeRF, rays_o: torch.Tensor, rays_d: torch.Tensor, colors: torch.Tensor, steps: int, batch: int, lr: float, near: float, far: float, n_samples: int, seed: int) -> list[float]:  # 训练 NeRF
    """在合成射线颜色上做 MSE 回归，统计 loss 下降。"""  # 函数说明
    generator = torch.Generator(device=rays_o.device).manual_seed(seed)  # 固定采样
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam
    losses: list[float] = []  # 记录损失
    model.train()  # 训练模式
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, rays_o.size(0), (batch,), generator=generator, device=rays_o.device)  # 批下标
        rendered, _, _ = render_rays(model, rays_o[index], rays_d[index], near, far, n_samples, perturb=True, generator=generator)  # 渲染
        loss = F.mse_loss(rendered, colors[index])  # 与解析颜色做 MSE
        optimizer.zero_grad()  # 清梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新
        losses.append(loss.item())  # 记录
    return losses  # 返回损失


@torch.no_grad()  # 评估不需要梯度
def render_view(model: NeRF, rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float, n_samples: int, image_size: int) -> torch.Tensor:  # 渲染整张图
    """返回 (H,W,3) 的 RGB 图像。"""  # 函数说明
    model.eval()  # 评估模式
    color, _, _ = render_rays(model, rays_o, rays_d, near, far, n_samples, perturb=False)  # (H*W,3)
    return color.view(image_size, image_size, 3)  # 还原为图像


def make_point_clouds(n_samples: int, n_points: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:  # 合成点云二分类数据
    """一半球面点、一半立方体表面点，标签 0/1。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定采样
    points = torch.empty(n_samples, n_points, 3)  # 点云张量
    labels = torch.zeros(n_samples, dtype=torch.long)  # 标签
    for i in range(n_samples):  # 逐样本
        if i % 2 == 0:  # 球面
            sample = torch.randn(n_points, 3, generator=generator)  # 高斯点
            points[i] = sample / sample.norm(dim=-1, keepdim=True)  # 投影到单位球
        else:  # 立方体表面
            sample = torch.rand(n_points, 3, generator=generator) * 2.0 - 1.0  # 立方体内均匀
            axis = torch.randint(0, 3, (n_points,), generator=generator)  # 选表面轴
            signs = torch.randint(0, 2, (n_points,), generator=generator) * 2.0 - 1.0  # 正负符号
            sample[torch.arange(n_points), axis] = signs  # 把该轴推到 ±1
            points[i] = sample  # 记录立方体点
            labels[i] = 1  # 立方体标签
    return points, labels  # 返回点云与标签


class PointNetEncoder(nn.Module):  # 逐点 MLP + 置换不变池化
    """共享 MLP 处理每个点，再对点维度做 max/mean 池化。"""  # 类说明
    def __init__(self, hidden: int = 64, pool: str = "max") -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.pool = pool  # 池化方式
        self.per_point = nn.Sequential(nn.Linear(3, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())  # 逐点共享 MLP
    def forward(self, points: torch.Tensor) -> torch.Tensor:  # 前向
        features = self.per_point(points)  # (B,P,H)
        if self.pool == "max":  # 最大池化
            return features.max(dim=1).values  # (B,H)
        return features.mean(dim=1)  # (B,H)


class PointNetClassifier(nn.Module):  # 点云分类器
    """PointNetEncoder + 线性分类头。"""  # 类说明
    def __init__(self, hidden: int = 64, pool: str = "max") -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.encoder = PointNetEncoder(hidden, pool)  # 编码器
        self.head = nn.Linear(hidden, 2)  # 二分类头
    def forward(self, points: torch.Tensor) -> torch.Tensor:  # 前向
        return self.head(self.encoder(points))  # (B,2)


class FlattenClassifier(nn.Module):  # 固定顺序基线
    """直接展平点云，不能处理点的置换。"""  # 类说明
    def __init__(self, n_points: int, hidden: int = 128) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(nn.Linear(3 * n_points, hidden), nn.ReLU(), nn.Linear(hidden, 2))  # MLP
    def forward(self, points: torch.Tensor) -> torch.Tensor:  # 前向
        return self.net(points.reshape(points.size(0), -1))  # 展平后分类


def train_point_classifier(model: nn.Module, points: torch.Tensor, labels: torch.Tensor, steps: int, batch: int, lr: float, seed: int) -> list[float]:  # 训练点云分类器
    """逐点/展平模型都用交叉熵训练。"""  # 函数说明
    generator = torch.Generator(device=points.device).manual_seed(seed)  # 固定采样
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam
    losses: list[float] = []  # 记录损失
    model.train()  # 训练模式
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, points.size(0), (batch,), generator=generator, device=points.device)  # 批下标
        loss = F.cross_entropy(model(points[index]), labels[index])  # 交叉熵
        optimizer.zero_grad()  # 清梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新
        losses.append(loss.item())  # 记录
    return losses  # 返回损失


@torch.no_grad()  # 评估不需要梯度
def point_accuracy(model: nn.Module, points: torch.Tensor, labels: torch.Tensor) -> float:  # 点云分类准确率
    """返回正确率。"""  # 函数说明
    model.eval()  # 评估模式
    return (model(points).argmax(dim=-1) == labels).float().mean().item()  # 准确率


def permute_point_clouds(points: torch.Tensor, seed: int) -> torch.Tensor:  # 随机置换点顺序
    """每个样本独立打乱点维度。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定置换
    order = torch.stack([torch.randperm(points.size(1), generator=generator) for _ in range(points.size(0))])  # (B,P)
    order = order.to(points.device)  # 迁到设备
    return torch.gather(points, 1, order.unsqueeze(-1).expand(-1, -1, 3))  # 按置换重排


def permutation_error(encoder: nn.Module, points: torch.Tensor, seed: int) -> float:  # 编码器置换不变性误差
    """比较原顺序与置换顺序的编码最大差异。"""  # 函数说明
    with torch.no_grad():  # 不记录梯度
        original = encoder(points)  # 原编码
        permuted = encoder(permute_point_clouds(points, seed))  # 置换后编码
        return (original - permuted).abs().max().item()  # 最大差异


def total_params(model: nn.Module) -> int:  # 统计参数量
    return sum(p.numel() for p in model.parameters())  # 逐个参数累加
