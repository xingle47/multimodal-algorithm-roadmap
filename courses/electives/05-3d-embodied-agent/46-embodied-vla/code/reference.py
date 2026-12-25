# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""具身 VLA 机制实验：合成 2D 轨迹、动作分位 token、action chunking 与 DDPM Diffusion Policy。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import math  # 正弦时间嵌入用到 log/exp
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 导入函数式接口

HORIZON = 8  # 默认动作块长度
IMAGE_SIZE = 16  # 合成图像边长
ACTION_SCALE = 2.0  # 动作归一化尺度：世界坐标增量除以它
NUM_CORNERS = 4  # 候选目标角落个数
TARGET_NOISE = 0.04  # 目标位置的合成噪声


def make_vla_data(n: int, image_size: int = IMAGE_SIZE, seed: int = 0) -> dict:  # 生成合成 VLA 数据
    """生成起点、四个候选目标、指令 one-hot、目标增量和合成图像。"""  # 数据说明
    generator = torch.Generator().manual_seed(seed)  # 固定数据随机种子
    start = torch.rand(n, 2, generator=generator) * 1.6 - 0.8  # 起点均匀分布 (n,2)
    index = torch.randint(0, NUM_CORNERS, (n,), generator=generator)  # 指令选中的目标编号 (n,)
    corners = torch.tensor([[-0.75, 0.75], [0.75, 0.75], [-0.75, -0.75], [0.75, -0.75]])  # 四个候选目标角落
    target = corners[index] + TARGET_NOISE * torch.randn(n, 2, generator=generator)  # 真实目标位置 (n,2)
    instruction = F.one_hot(index, NUM_CORNERS).float()  # 指令特征 (n,4)
    delta = target - start  # 目标相对起点的位移 (n,2)
    images = render_vla_image(start, corners, image_size)  # 合成图像 (n,1,S,S)
    data = {"start": start, "target": target, "instruction": instruction, "delta": delta, "images": images, "corners": corners}  # 打包数据
    return data  # 返回数据字典


def render_vla_image(start: torch.Tensor, corners: torch.Tensor, image_size: int = IMAGE_SIZE) -> torch.Tensor:  # 渲染起点与候选目标
    """用高斯斑点把起点和四个候选目标画成单通道合成图；指令决定选哪个目标。"""  # 渲染说明
    n = start.size(0)  # 样本数
    coords = torch.linspace(-1.0, 1.0, image_size, device=start.device)  # 归一化图像坐标
    grid_x, grid_y = torch.meshgrid(coords, coords, indexing="ij")  # 像素中心网格 (S,S)
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (S,S,2)
    stack = torch.cat([start.unsqueeze(1), corners.unsqueeze(0).expand(n, -1, -1)], dim=1)  # (n,5,2) 起点+四个目标
    diff = stack[:, :, None, None, :] - grid[None, None, :, :, :]  # 每像素相对位移 (n,5,S,S,2)
    d2 = (diff ** 2).sum(dim=-1)  # 平方距离 (n,5,S,S)
    blobs = torch.exp(-d2 / (2.0 * 0.08 ** 2))  # 高斯斑点响应
    image = blobs[:, 0] + 0.7 * blobs[:, 1:].sum(dim=1)  # 起点更亮，四个目标较暗
    return image.clamp(0.0, 1.0).unsqueeze(1)  # 返回 (n,1,S,S)


def normalize_actions(actions: torch.Tensor) -> torch.Tensor:  # 世界增量 -> 归一化动作
    """把世界坐标动作增量缩放到固定尺度。"""  # 归一化说明
    return actions / ACTION_SCALE  # 除以固定尺度


def denormalize_actions(actions: torch.Tensor) -> torch.Tensor:  # 归一化动作 -> 世界增量
    """把归一化动作还原为世界坐标增量。"""  # 反归一化说明
    return actions * ACTION_SCALE  # 乘回固定尺度


def make_teacher_chunks(delta: torch.Tensor, remaining: torch.Tensor, horizon: int) -> torch.Tensor:  # 由剩余步数构造教师动作块
    """每步指令为 delta/remaining，重复 horizon 次；remaining>=horizon 时不会越界。"""  # 教师说明
    ratio = delta / remaining.unsqueeze(1)  # 每步需要走的位移 (N,2)
    return ratio.unsqueeze(1).expand(-1, horizon, -1).contiguous()  # (N,horizon,2)


def build_quantile_bins(actions: torch.Tensor, num_bins: int = 32) -> torch.Tensor:  # 按分位数切分动作
    """对每个动作维度独立计算 num_bins+1 个分位边界。"""  # 分箱说明
    flat = normalize_actions(actions).reshape(-1, 2)  # (N*H,2) 归一化动作
    probs = torch.linspace(0.0, 1.0, num_bins + 1, device=actions.device)  # 含两端的累计分位
    bounds = torch.stack([torch.quantile(flat[:, dim], probs) for dim in range(2)], dim=0)  # (2,B+1)
    return bounds  # 返回每维边界


def encode_actions(actions: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:  # 连续动作 -> 分位 bin 下标
    """用每维内部边界做 bucketize，返回 (N,H,2) 的整数 token。"""  # 编码说明
    normalized = normalize_actions(actions)  # (N,H,2)
    inner = bounds[:, 1:-1]  # 每维的内部边界 (2,B-1)
    indices = [torch.bucketize(normalized[..., dim].contiguous(), inner[dim]) for dim in range(2)]  # 逐维分箱
    stacked = torch.stack(indices, dim=-1)  # (N,H,2)
    return stacked.clamp(0, bounds.size(1) - 2)  # 限幅到 [0,B-1]


def decode_actions(indices: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:  # 分位 bin 下标 -> 归一化动作
    """取每个 bin 的区间中心作为反量化动作。"""  # 解码说明
    centers = (bounds[:, :-1] + bounds[:, 1:]) / 2.0  # (2,B) 每格中心
    values = [centers[dim][indices[..., dim]] for dim in range(2)]  # 逐维查表
    return torch.stack(values, dim=-1)  # (N,H,2) 归一化动作


def make_conv_encoder() -> nn.Module:  # 小型卷积编码器
    """合成图 -> 64 维图像特征。"""  # 编码器说明
    return nn.Sequential(nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten())  # 16x16 -> 64 维


class VLAHead(nn.Module):  # 最小 VLA 动作头：图像+状态+指令+剩余步数 -> 动作块
    def __init__(self, horizon: int = 1, discrete: bool = False, num_bins: int = 32, hidden: int = 128) -> None:  # 配置动作头
        super().__init__()  # 初始化父类
        self.horizon = horizon  # 预测的动作块长度
        self.discrete = discrete  # 是否用离散 token 预测
        self.num_bins = num_bins  # 每维分位 bin 数
        self.encoder = make_conv_encoder()  # 图像编码器 (B,1,S,S) -> (B,64)
        self.backbone = nn.Sequential(nn.Linear(64 + 2 + NUM_CORNERS + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())  # 融合图像/起点/指令/阶段
        out_dim = horizon * 2 * num_bins if discrete else horizon * 2  # 输出维度
        self.head = nn.Linear(hidden, out_dim)  # 动作输出层

    def forward(self, image: torch.Tensor, state: torch.Tensor, instruction: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:  # 前向预测动作块
        """phase 是剩余步数/HORIZON；输出 (B,H,2) 或 (B,H,2,B)。"""  # 形状说明
        features = self.encoder(image)  # (B,64) 图像特征
        observation = torch.cat([features, state, instruction, phase.unsqueeze(1)], dim=1)  # (B,71) 观测
        hidden = self.backbone(observation)  # (B,128)
        output = self.head(hidden)  # (B,out_dim)
        if self.discrete:  # 离散 token 模式
            return output.view(-1, self.horizon, 2, self.num_bins)  # (B,H,2,B)
        return output.view(-1, self.horizon, 2)  # (B,H,2)


@torch.no_grad()  # 闭环评估不需要梯度
def rollout_distance(model: VLAHead, data: dict, mode: str = "continuous", bins: torch.Tensor | None = None, steps: int = HORIZON) -> torch.Tensor:  # 闭环执行并返回末态距离
    """按动作块重规划执行 steps 步，返回每个样本到目标的 L2 距离。"""  # 评估说明
    state = data["start"].clone()  # 当前末端位置 (N,2)
    target = data["target"]  # 目标位置 (N,2)
    instruction = data["instruction"]  # 指令特征 (N,4)
    corners = data["corners"]  # 四个候选目标
    horizon = model.horizon  # 每次规划的长度
    steps_done = 0  # 已执行步数
    while steps_done < steps:  # 逐步重规划
        image = render_vla_image(state, corners)  # 按当前状态重渲染 (N,1,S,S)
        phase = torch.full((state.size(0),), (steps - steps_done) / steps, device=state.device)  # 剩余步数比例
        output = model(image, state, instruction, phase)  # 预测动作块
        if mode == "discrete":  # 离散头需要取 argmax 并解码
            chunk = decode_actions(output.argmax(dim=-1), bins)  # (N,H,2)
        else:  # 连续头直接输出
            chunk = output  # (N,H,2)
        use = min(horizon, steps - steps_done)  # 本次实际执行的步数
        for step in range(use):  # 顺序执行块内动作
            state = state + denormalize_actions(chunk[:, step])  # 更新末端位置
        steps_done += use  # 累计执行步数
    return (state - target).norm(dim=1)  # 每个样本的末态距离


@torch.no_grad()  # 评估不需要梯度
def first_action_mse(model: VLAHead, data: dict, mode: str = "continuous", bins: torch.Tensor | None = None) -> float:  # 首步动作误差
    """在初始观测（剩余 HORIZON 步）上比较首步动作与世界坐标真值的 MSE。"""  # 误差说明
    phase = torch.ones(data["images"].size(0), device=data["images"].device)  # 初始阶段 phase=1
    output = model(data["images"], data["start"], data["instruction"], phase)  # 在初始观测上规划
    if mode == "discrete":  # 离散头取 argmax 再解码
        prediction = decode_actions(output.argmax(dim=-1), bins)  # 归一化动作块
    else:  # 连续头直接输出
        prediction = output  # 归一化动作块
    predicted_world = denormalize_actions(prediction[:, :1])  # 只取第一步并还原尺度
    target_world = data["delta"][:, None, :] / HORIZON  # 初始阶段每步真值
    return F.mse_loss(predicted_world, target_world).item()  # 返回 MSE


@torch.no_grad()  # 评估不需要梯度
def discrete_token_accuracy(model: VLAHead, data: dict, bins: torch.Tensor) -> float:  # 离散 token 准确率
    """统计初始阶段动作 token 的逐位 argmax 准确率。"""  # 准确率说明
    phase = torch.ones(data["images"].size(0), device=data["images"].device)  # 初始阶段 phase=1
    logits = model(data["images"], data["start"], data["instruction"], phase)  # (N,H,2,B)
    remaining = torch.full((data["images"].size(0),), HORIZON, device=data["images"].device)  # 初始剩余步数
    teacher = make_teacher_chunks(data["delta"], remaining, model.horizon)  # 初始阶段教师动作块
    labels = encode_actions(teacher, bins)  # (N,H,2)
    return (logits.argmax(dim=-1) == labels).float().mean().item()  # 逐 token 准确率


class ObsEncoder(nn.Module):  # 扩散策略的观测编码器
    def __init__(self, obs_dim: int = 32, hidden: int = 64) -> None:  # 配置观测编码器
        super().__init__()  # 初始化父类
        self.cnn = make_conv_encoder()  # 图像编码器 -> (B,64)
        self.proj = nn.Sequential(nn.Linear(64 + 2 + NUM_CORNERS + 1, hidden), nn.SiLU(), nn.Linear(hidden, obs_dim))  # 图像/状态/指令/阶段 -> obs_dim

    def forward(self, image: torch.Tensor, state: torch.Tensor, instruction: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:  # 计算观测向量
        """返回 (B,obs_dim) 的条件向量。"""  # 形状说明
        features = self.cnn(image)  # (B,64)
        return self.proj(torch.cat([features, state, instruction, phase.unsqueeze(1)], dim=1))  # (B,obs_dim)


def sinusoidal_embedding(t: torch.Tensor, dim: int = 16) -> torch.Tensor:  # 时间步正弦嵌入
    """把整数时间步映射为 dim 维向量。"""  # 嵌入说明
    half = dim // 2  # sin 与 cos 各占一半
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)  # 几何频率
    angle = t.float().unsqueeze(1) * freq.unsqueeze(0)  # (B,half)
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=1)  # (B,dim)


def linear_beta_schedule(num_steps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 线性 beta 调度
    """返回 beta、alpha 和累计 alpha_bar。"""  # 调度说明
    betas = torch.linspace(beta_start, beta_end, num_steps)  # beta_t
    alphas = 1.0 - betas  # alpha_t
    alphas_cumprod = torch.cumprod(alphas, dim=0)  # alpha_bar_t
    return betas, alphas, alphas_cumprod  # 返回三项


def q_sample(x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor, alphas_cumprod: torch.Tensor) -> torch.Tensor:  # 前向加噪闭式
    """x_t = sqrt(alpha_bar) x0 + sqrt(1-alpha_bar) noise。"""  # 加噪说明
    alpha_bar = alphas_cumprod.to(x0.device)[t].view(-1, 1)  # (B,1)
    return alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise  # (B,D)


class DPEpsNet(nn.Module):  # 扩散策略的噪声预测 MLP
    def __init__(self, action_dim: int, obs_dim: int = 32, time_dim: int = 16, hidden: int = 128) -> None:  # 配置噪声网络
        super().__init__()  # 初始化父类
        self.time_dim = time_dim  # 时间嵌入维度
        self.net = nn.Sequential(nn.Linear(action_dim + time_dim + obs_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, action_dim))  # 三 MLP

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:  # 预测噪声
        """输入带噪动作块、时间步和观测条件，输出同形状噪声。"""  # 形状说明
        time_embedding = sinusoidal_embedding(t, self.time_dim)  # (B,time_dim)
        concatenated = torch.cat([x_t, time_embedding, obs], dim=1)  # 拼接条件
        return self.net(concatenated)  # (B,action_dim)


@torch.no_grad()  # 采样不需要梯度
def diffusion_sample_actions(eps_model: nn.Module, obs: torch.Tensor, action_dim: int, betas: torch.Tensor, alphas: torch.Tensor, alphas_cumprod: torch.Tensor, generator: torch.Generator) -> torch.Tensor:  # DDPM 采样归一化动作块
    """从高斯噪声反向去噪，返回 (N,H,2) 的归一化动作块。"""  # 采样说明
    device = obs.device  # 设备
    horizon = action_dim // 2  # 动作块长度
    x = torch.randn(obs.size(0), action_dim, generator=generator, device=device)  # 初始噪声 (N,2H)
    for t_index in reversed(range(betas.numel())):  # 从 T-1 到 0
        t = torch.full((obs.size(0),), t_index, device=device, dtype=torch.long)  # 当前时间批
        eps = eps_model(x, t, obs)  # 预测噪声
        mean = (x - betas[t_index] / (1.0 - alphas_cumprod[t_index]).sqrt() * eps) / alphas[t_index].sqrt()  # 后验均值
        if t_index > 0:  # 非最后一步
            noise = torch.randn(x.shape, generator=generator, device=device)  # 新噪声
            x = mean + betas[t_index].sqrt() * noise  # 祖先采样
        else:  # 最后一步
            x = mean  # 不加噪
    return x.view(-1, horizon, 2)  # 返回归一化动作块


def total_params(model: nn.Module) -> int:  # 统计参数量
    """返回可训练参数总数。"""  # 参数量说明
    return sum(parameter.numel() for parameter in model.parameters())  # 累加
