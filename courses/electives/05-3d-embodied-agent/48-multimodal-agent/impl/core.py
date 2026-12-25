"""A synthetic MiniWeb environment plus a small vision-and-tools agent.

This is a mechanism-level teaching implementation inspired by VisualWebArena,
not a reproduction of the benchmark. Each task is an instruction with three
fields: search KEYWORD, then click the tile whose rendered color and shape
match COLOR and SHAPE. Clicks are masked until the `search` tool is called with
the correct keyword; after that the agent sees four 16x16 RGB tiles.

Only torch and the Python standard library are used. Everything is synthetic
and deterministic.
"""

from __future__ import annotations  # 延迟类型注解求值，兼容 Python 3.7+
import torch  # 导入 PyTorch 主包
from torch import nn  # 导入 nn.Module 等神经网络组件
from torch.nn import functional as F  # 导入 cross_entropy 等函数式接口

COLOR_NAMES = ["red", "blue", "green", "yellow"]  # 合成商品图使用的 4 种颜色名
COLOR_RGB = torch.tensor(  # 颜色名到 RGB 的映射，形状 (4,3)
    [  # 开始 RGB 颜色列表
        [0.90, 0.10, 0.10],  # red 通道值
        [0.10, 0.30, 0.90],  # blue 通道值
        [0.10, 0.70, 0.20],  # green 通道值
        [0.95, 0.80, 0.10],  # yellow 通道值
    ],  # 结束 RGB 颜色列表
    dtype=torch.float32,  # 用 float32 渲染，与神经网络输入一致
)  # 结束颜色表
SHAPE_NAMES = ["circle", "square", "triangle"]  # 合成商品图使用的 3 种形状名
KEYWORDS = ["lamp", "mug", "chair", "shoes", "shirt", "book"]  # 搜索工具可接收的 6 个关键词
NUM_SLOTS = 4  # 结果页固定显示 4 个商品图块
TILE_SIZE = 16  # 每个商品图块 16x16 像素
HIDDEN = 64  # 文本/视觉共享特征维度
ACTION_TOOL = 0  # 动作类型 0：调用 search 工具
ACTION_CLICK = 1  # 动作类型 1：点击一个结果图块
ACTION_STOP = 2  # 动作类型 2：停止并放弃任务
NUM_TYPES = 3  # 动作类型总数
KEYWORD_OFFSET = 0  # 关键词 token id 的起始偏移
COLOR_OFFSET = len(KEYWORDS)  # 颜色 token id 的起始偏移
SHAPE_OFFSET = len(KEYWORDS) + len(COLOR_NAMES)  # 形状 token id 的起始偏移
VOCAB_SIZE = len(KEYWORDS) + len(COLOR_NAMES) + len(SHAPE_NAMES)  # 指令词表大小，共 13

_GRID = torch.linspace(-1.0, 1.0, TILE_SIZE)  # 像素坐标从 -1 到 1，共 16 个点
_GRID_Y, _GRID_X = torch.meshgrid(_GRID, _GRID, indexing="ij")  # 生成 (16,16) 的 y/x 坐标网格
_SHAPE_MASKS = torch.stack(  # 预先构造 3 个形状的二值掩码
    [  # 开始形状掩码列表
        (_GRID_X**2 + _GRID_Y**2) <= 0.55,  # circle：到中心距离小于半径，约 0.74
        (_GRID_X.abs() <= 0.6) & (_GRID_Y.abs() <= 0.6),  # square：中心正方形
        (_GRID_Y >= -0.8) & (_GRID_Y <= 0.8) & (_GRID_X.abs() <= (0.8 - _GRID_Y) * 0.9),  # triangle：顶点在上、向下变宽
    ],  # 结束形状掩码列表
    dim=0,  # 堆叠成 (3,16,16)
).float()  # 转成 float32，方便与 RGB 相乘


def render_tiles(specs: torch.Tensor) -> torch.Tensor:  # 把 (B,K,2) 的颜色/形状编号渲染成图像
    color_idx = specs[..., 0].long()  # (B,K) 颜色编号
    shape_idx = specs[..., 1].long()  # (B,K) 形状编号
    masks = _SHAPE_MASKS.to(specs.device)[shape_idx]  # (B,K,16,16) 选中每个图块的形状掩码
    colors = COLOR_RGB.to(specs.device)[color_idx]  # (B,K,3) 选中每个图块的颜色
    colors = colors.unsqueeze(-1).unsqueeze(-1)  # (B,K,3,1,1)，便于广播
    masks = masks.unsqueeze(2)  # (B,K,1,16,16)，便于广播到 RGB 通道
    background = torch.ones_like(colors)  # (B,K,3,1,1) 白色背景
    images = background * (1.0 - masks) + colors * masks  # (B,K,3,16,16) 形状内填颜色，外部保持白色
    return images  # 返回合成的“截图”张量


def make_tasks(num_tasks: int, seed: int) -> dict[str, torch.Tensor]:  # 合成一批视觉网页任务
    generator = torch.Generator().manual_seed(seed)  # 独立的随机数生成器，保证可复现
    keyword = torch.randint(0, len(KEYWORDS), (num_tasks,), generator=generator)  # (N,) 搜索关键词编号
    color = torch.randint(0, len(COLOR_NAMES), (num_tasks,), generator=generator)  # (N,) 目标颜色编号
    shape = torch.randint(0, len(SHAPE_NAMES), (num_tasks,), generator=generator)  # (N,) 目标形状编号
    target_slot = torch.randint(0, NUM_SLOTS, (num_tasks,), generator=generator)  # (N,) 目标图块所在的槽位
    other_shape = (shape + 1 + torch.randint(0, len(SHAPE_NAMES) - 1, (num_tasks,), generator=generator)) % len(SHAPE_NAMES)  # 与目标同色但不同形的干扰项形状
    other_color = (color + 1 + torch.randint(0, len(COLOR_NAMES) - 1, (num_tasks,), generator=generator)) % len(COLOR_NAMES)  # 与目标同形但不同色的干扰项颜色
    second_color = (other_color + 1 + torch.randint(0, len(COLOR_NAMES) - 2, (num_tasks,), generator=generator)) % len(COLOR_NAMES)  # 第三种颜色，用于“颜色和形状都不匹配”的干扰项
    second_color = torch.where(second_color == color, (second_color + 1) % len(COLOR_NAMES), second_color)  # 避免与目标颜色重复
    second_shape = (len(SHAPE_NAMES) - 1) - shape - other_shape  # 3 种形状里剩下的那个，保证与目标和同色项都不同
    target = torch.stack([color, shape], dim=-1)  # (N,2) 目标图块的 (颜色, 形状)
    same_color = torch.stack([color, other_shape], dim=-1)  # (N,2) 仅共享颜色的干扰项
    same_shape = torch.stack([other_color, shape], dim=-1)  # (N,2) 仅共享形状的干扰项
    neither = torch.stack([second_color, second_shape], dim=-1)  # (N,2) 颜色、形状都不共享的干扰项
    base = torch.stack([target, same_color, same_shape, neither], dim=1)  # (N,4,2) 目标固定在第 0 位
    slots = torch.arange(NUM_SLOTS).unsqueeze(0)  # (1,4) 槽位编号
    is_target = slots == target_slot.unsqueeze(1)  # (N,4) 标记哪个槽位放目标
    distractor_idx = torch.cumsum((~is_target).long(), dim=1)  # (N,4) 非目标槽位依次取 1,2,3 号干扰项
    order = torch.where(is_target, torch.zeros_like(distractor_idx), distractor_idx)  # (N,4) 目标槽位取 0 号目标
    specs = torch.gather(base, 1, order.unsqueeze(-1).expand(-1, -1, 2))  # (N,4,2) 按槽位重排后得到每页的 4 个图块配置
    images = render_tiles(specs)  # (N,4,3,16,16) 渲染四宫格“截图”
    tokens = torch.stack([keyword + KEYWORD_OFFSET, color + COLOR_OFFSET, shape + SHAPE_OFFSET], dim=-1)  # (N,3) 三字段指令 token
    return {"tokens": tokens, "images": images, "keyword": keyword, "target_slot": target_slot}  # 返回任务数据字典


class MiniWebEnv:  # 单个任务的合成网页环境
    def __init__(self, task: dict[str, torch.Tensor], tools_enabled: bool) -> None:  # task 是 make_tasks 中的单条
        self.tokens = task["tokens"]  # (3,) 指令 token
        self.images = task["images"]  # (4,3,16,16) 结果页四宫格
        self.keyword = int(task["keyword"])  # 正确搜索关键词的编号
        self.target_slot = int(task["target_slot"])  # 目标图块所在槽位
        self.tools_enabled = tools_enabled  # 是否允许调用 search 工具
        self.has_results = False  # 初始为首页，尚未出现结果
        self.steps = 0  # 已执行动作数
        self.done = False  # 回合是否结束
        self.success = False  # 是否成功点中目标

    def legal_type_mask(self, device: torch.device) -> torch.Tensor:  # 返回 (3,) 布尔掩码，True 表示该动作类型当前合法
        mask = torch.zeros(NUM_TYPES, dtype=torch.bool, device=device)  # 先全部设为非法
        mask[ACTION_STOP] = True  # 任何状态都可以停止
        if self.tools_enabled:  # 工具可用时
            mask[ACTION_TOOL] = True  # 允许调用搜索工具
        if self.has_results:  # 结果页出现后
            mask[ACTION_CLICK] = True  # 才允许点击图块
        return mask  # 返回合法动作类型掩码

    def step(self, action_type: int, arg: int) -> None:  # 执行一次动作，arg 是关键词编号或槽位编号
        self.steps += 1  # 步数加一
        if action_type == ACTION_STOP:  # 停止动作
            self.done = True  # 回合结束
        elif action_type == ACTION_TOOL:  # 工具调用
            if self.tools_enabled and arg == self.keyword:  # 关键词正确才返回结果
                self.has_results = True  # 进入结果页
        elif action_type == ACTION_CLICK:  # 点击动作
            if self.has_results:  # 只有结果页存在时点击才有效
                self.done = True  # 回合结束
                self.success = arg == self.target_slot  # 点中目标槽位才算成功


class TextEncoder(nn.Module):  # 把三字段指令编码成一个向量
    def __init__(self) -> None:  # 构造函数
        super().__init__()  # 初始化 nn.Module
        self.embedding = nn.Embedding(VOCAB_SIZE, 16)  # 词表 13，每个 token 16 维
        self.proj = nn.Sequential(nn.Linear(3 * 16, HIDDEN), nn.ReLU())  # 3 个字段拼接后投影到 64 维

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # tokens: (B,3) 整数 token
        emb = self.embedding(tokens)  # (B,3,16)
        flat = emb.reshape(emb.shape[0], -1)  # (B,48)
        return self.proj(flat)  # (B,64)


class TileEncoder(nn.Module):  # 用一个小卷积网络看每个 16x16 商品图块
    def __init__(self) -> None:  # 构造函数
        super().__init__()  # 初始化 nn.Module
        self.conv = nn.Sequential(  # 两层卷积，提取颜色/形状特征
            nn.Conv2d(3, 16, kernel_size=3, padding=1),  # (B,3,16,16) -> (B,16,16,16)
            nn.ReLU(),  # 非线性激活
            nn.MaxPool2d(2),  # 16x16 -> 8x8
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # (B,16,8,8) -> (B,32,8,8)
            nn.ReLU(),  # 非线性激活
            nn.MaxPool2d(2),  # 8x8 -> 4x4
        )  # 结束卷积序列
        self.head = nn.Sequential(nn.Linear(32 * 4 * 4, HIDDEN), nn.ReLU())  # 512 维展平后投影到 64 维

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,K,3,16,16)
        b, k = images.shape[0], images.shape[1]  # batch 和图块数
        x = images.reshape(b * k, 3, TILE_SIZE, TILE_SIZE)  # (B*K,3,16,16) 合并前两维
        x = self.conv(x)  # (B*K,32,4,4)
        x = x.reshape(b * k, -1)  # (B*K,512)
        x = self.head(x)  # (B*K,64)
        return x.reshape(b, k, HIDDEN)  # (B,K,64)


class AgentPolicy(nn.Module):  # 分解式多模态策略：动作类型 + 工具参数 + 点击槽位
    def __init__(self) -> None:  # 构造函数
        super().__init__()  # 初始化 nn.Module
        self.text_encoder = TextEncoder()  # 指令文本编码器
        self.tile_encoder = TileEncoder()  # 图块视觉编码器
        self.slot_embedding = nn.Embedding(NUM_SLOTS, HIDDEN)  # 4 个槽位的位置嵌入
        self.type_head = nn.Sequential(nn.Linear(HIDDEN + 1, 32), nn.ReLU(), nn.Linear(32, NUM_TYPES))  # 动作类型头，输入为文本特征 + has_results 标量
        self.tool_head = nn.Linear(HIDDEN, len(KEYWORDS))  # 工具参数头：输出 6 个关键词的 logits
        self.click_head = nn.Sequential(nn.Linear(2 * HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, 1))  # 点击打分头：输入文本特征 + 图块特征

    def forward(self, tokens: torch.Tensor, images: torch.Tensor, has_results: torch.Tensor, vision: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回三类动作 logits
        b = tokens.shape[0]  # batch 大小
        text = self.text_encoder(tokens)  # (B,64)
        if vision:  # 有视觉输入时
            tiles = self.tile_encoder(images)  # (B,K,64)
        else:  # 无视觉消融
            tiles = torch.zeros(b, images.shape[1], HIDDEN, device=tokens.device)  # (B,K,64) 视觉特征全部置零
        tiles = tiles * has_results[:, None, None]  # 首页没有结果图块，把视觉特征乘 0 屏蔽
        tiles = tiles + self.slot_embedding.weight.unsqueeze(0)  # (B,K,64) 加上槽位位置嵌入
        type_input = torch.cat([text, has_results.unsqueeze(-1)], dim=-1)  # (B,65)
        type_logits = self.type_head(type_input)  # (B,3)
        tool_logits = self.tool_head(text)  # (B,6)
        text_tiles = text.unsqueeze(1).expand(-1, tiles.shape[1], -1)  # (B,K,64) 把文本特征广播到每个槽位
        click_logits = self.click_head(torch.cat([text_tiles, tiles], dim=-1)).squeeze(-1)  # (B,K) 每个槽位的点击分数
        return type_logits, tool_logits, click_logits  # 返回三类动作 logits


def compute_bc_loss(policy: nn.Module, batch: dict[str, torch.Tensor], vision: bool, tools: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:  # 两阶段行为克隆损失
    tokens = batch["tokens"]  # (B,3)
    images = batch["images"]  # (B,K,3,16,16)
    b = tokens.shape[0]  # batch 大小
    device = tokens.device  # 当前设备
    home = torch.zeros(b, device=device)  # 首页：has_results=0
    results = torch.ones(b, device=device)  # 结果页：has_results=1
    type0, tool0, _ = policy(tokens, images, home, vision=vision)  # 首页前向；点击分数这里用不到
    target0 = ACTION_TOOL if tools else ACTION_STOP  # 有工具时专家在首页调用 search，否则只能 stop
    type0_target = torch.full((b,), target0, dtype=torch.long, device=device)  # (B,) 首页动作类型标签
    loss_type0 = F.cross_entropy(type0, type0_target)  # 首页动作类型交叉熵
    if tools:  # 工具可用时
        loss_search = F.cross_entropy(tool0, batch["keyword"])  # 工具参数必须是正确关键词
    else:  # 工具关闭时
        loss_search = torch.zeros((), device=device)  # 没有工具参数监督，损失为 0
    type1, _, click1 = policy(tokens, images, results, vision=vision)  # 结果页前向
    type1_target = torch.full((b,), ACTION_CLICK, dtype=torch.long, device=device)  # (B,) 结果页专家动作是点击
    loss_type1 = F.cross_entropy(type1, type1_target)  # 结果页动作类型交叉熵
    loss_click = F.cross_entropy(click1, batch["target_slot"])  # 点击槽位交叉熵，要求视觉 grounding
    total = loss_type0 + loss_type1 + loss_search + loss_click  # 四项相加作为总损失
    parts = {"type": loss_type0 + loss_type1, "search": loss_search, "click": loss_click}  # 分项日志
    return total, parts  # 返回总损失与分项


@torch.no_grad()  # 推理阶段不记录梯度
def run_episode(policy: nn.Module, task: dict[str, torch.Tensor], vision: bool, tools: bool, device: torch.device, max_steps: int = 4) -> dict[str, float]:  # 在一个任务上运行完整 agent 循环
    env = MiniWebEnv(task, tools_enabled=tools)  # 构造环境
    tokens = task["tokens"].unsqueeze(0).to(device)  # (1,3)
    images = task["images"].unsqueeze(0).to(device)  # (1,K,3,16,16)
    tool_attempts = 0  # 工具调用次数
    tool_correct = 0  # 工具参数正确次数
    click_attempts = 0  # 点击次数
    click_correct = 0  # 点击命中次数
    reached = False  # 是否曾到达结果页
    for _ in range(max_steps):  # 最多交互 max_steps 步
        if env.done:  # 回合已结束就退出
            break  # 跳出循环
        has_results = torch.full((1,), float(env.has_results), device=device)  # (1,) 当前是否有结果页
        type_logits, tool_logits, click_logits = policy(tokens, images, has_results, vision=vision)  # 三类动作 logits
        mask = env.legal_type_mask(device)  # (3,) 合法动作类型
        type_logits = type_logits.masked_fill(~mask.unsqueeze(0), float("-inf"))  # 把非法动作类型设为 -inf
        action_type = int(type_logits.argmax(dim=-1).item())  # 贪心选动作类型
        if action_type == ACTION_TOOL:  # 调用工具
            arg = int(tool_logits.argmax(dim=-1).item())  # 贪心选关键词
            tool_attempts += 1  # 记录工具调用
            tool_correct += int(arg == env.keyword)  # 记录参数是否正确
        elif action_type == ACTION_CLICK:  # 点击图块
            arg = int(click_logits.argmax(dim=-1).item())  # 贪心选槽位
            click_attempts += 1  # 记录点击
            click_correct += int(arg == env.target_slot)  # 记录是否点中目标
        else:  # STOP
            arg = 0  # 停止动作不需要参数
        env.step(action_type, arg)  # 把动作交给环境执行
        reached = reached or env.has_results  # 记录是否进入过结果页
    return {"success": float(env.success), "reached": float(reached), "steps": float(env.steps), "tool_attempts": float(tool_attempts), "tool_correct": float(tool_correct), "click_attempts": float(click_attempts), "click_correct": float(click_correct)}  # 返回单回合统计


@torch.no_grad()  # 推理阶段不记录梯度
def evaluate(policy: nn.Module, data: dict[str, torch.Tensor], vision: bool, tools: bool, device: torch.device, max_steps: int = 4) -> dict[str, float | None]:  # 在整个数据集上评测
    policy.eval()  # 切到评估模式
    n = int(data["keyword"].shape[0])  # 任务数量
    success = 0.0  # 成功次数累计
    reached = 0.0  # 到达结果页次数累计
    tool_attempts = 0.0  # 工具调用次数累计
    tool_correct = 0.0  # 工具正确次数累计
    click_attempts = 0.0  # 点击次数累计
    click_correct = 0.0  # 点击正确次数累计
    total_steps = 0.0  # 总步数累计
    for i in range(n):  # 逐个测试任务
        task = {key: value[i] for key, value in data.items()}  # 取出第 i 条任务
        result = run_episode(policy, task, vision=vision, tools=tools, device=device, max_steps=max_steps)  # 跑 agent 循环
        success += result["success"]  # 累加成功率
        reached += result["reached"]  # 累加到达结果页比例
        tool_attempts += result["tool_attempts"]  # 累加工具调用数
        tool_correct += result["tool_correct"]  # 累加工具正确数
        click_attempts += result["click_attempts"]  # 累加点击次数
        click_correct += result["click_correct"]  # 累加点击命中数
        total_steps += result["steps"]  # 累加步数
    tool_acc = tool_correct / tool_attempts if tool_attempts > 0 else None  # 无工具调用时记为 None
    click_acc = click_correct / click_attempts if click_attempts > 0 else None  # 无点击时记为 None
    return {"success": success / n, "reached": reached / n, "tool_acc": tool_acc, "click_acc": click_acc, "avg_steps": total_steps / n}  # 返回汇总指标
