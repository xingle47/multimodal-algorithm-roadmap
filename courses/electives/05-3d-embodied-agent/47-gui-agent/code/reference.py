# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""GUI grounding 机制实验：坐标归一化、bbox IoC/IoU、动作 token、合成 UI 与点击头对照。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 导入函数式接口

try:  # 优先用 PIL 绘制合成界面
    from PIL import Image, ImageDraw  # PIL 绘图接口
    HAS_PIL = True  # 标记 PIL 可用
except ImportError:  # 没有 PIL 时回退到 torch 合成图
    HAS_PIL = False  # 标记 PIL 不可用

IMAGE_SIZE = 32  # 模型输入图像边长
NUM_ELEMENTS = 4  # 每个界面的控件数
TYPES = ("button", "input", "icon")  # 控件类型
COLORS = ((220, 60, 60), (60, 170, 90), (60, 110, 220), (230, 145, 40))  # 四种控件颜色
NUM_INSTRUCTIONS = len(COLORS)  # 指令类别数（目标颜色）


def normalize_point(point: torch.Tensor, width: int | float, height: int | float) -> torch.Tensor:  # 像素坐标 -> [0,1]
    """把 (...,2) 的像素坐标除以宽高，得到归一化坐标。"""  # 归一化说明
    scale = torch.tensor([float(width), float(height)], dtype=point.dtype, device=point.device)  # 宽高缩放向量
    return point / scale  # 逐维相除


def denormalize_point(point: torch.Tensor, width: int | float, height: int | float) -> torch.Tensor:  # [0,1] -> 像素坐标
    """把归一化坐标乘回宽高，得到像素坐标。"""  # 反归一化说明
    scale = torch.tensor([float(width), float(height)], dtype=point.dtype, device=point.device)  # 宽高缩放向量
    return point * scale  # 逐维相乘


def normalize_box(box: torch.Tensor, width: int | float, height: int | float) -> torch.Tensor:  # 像素 bbox -> 归一化 bbox
    """把 xyxy 像素框除以宽高，得到 [0,1] 框。"""  # 归一化说明
    scale = torch.tensor([float(width), float(height), float(width), float(height)], dtype=box.dtype, device=box.device)  # 四边缩放向量
    return box / scale  # 逐边相除


def denormalize_box(box: torch.Tensor, width: int | float, height: int | float) -> torch.Tensor:  # 归一化 bbox -> 像素 bbox
    """把 [0,1] xyxy 框乘回宽高，得到像素框。"""  # 反归一化说明
    scale = torch.tensor([float(width), float(height), float(width), float(height)], dtype=box.dtype, device=box.device)  # 四边缩放向量
    return box * scale  # 逐边相乘


def bbox_area(box: torch.Tensor) -> torch.Tensor:  # 计算框面积
    """box 形状 (...,4)，格式 xyxy，返回面积。"""  # 面积说明
    width = (box[..., 2] - box[..., 0]).clamp_min(0.0)  # 宽
    height = (box[..., 3] - box[..., 1]).clamp_min(0.0)  # 高
    return width * height  # 面积


def bbox_intersection(box_a: torch.Tensor, box_b: torch.Tensor) -> torch.Tensor:  # 计算交集面积
    """两个 xyxy 框的交集面积，支持批量广播。"""  # 交集说明
    left = torch.maximum(box_a[..., 0], box_b[..., 0])  # 左边界
    top = torch.maximum(box_a[..., 1], box_b[..., 1])  # 上边界
    right = torch.minimum(box_a[..., 2], box_b[..., 2])  # 右边界
    bottom = torch.minimum(box_a[..., 3], box_b[..., 3])  # 下边界
    return (right - left).clamp_min(0.0) * (bottom - top).clamp_min(0.0)  # 交集面积


def bbox_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> torch.Tensor:  # 交并比
    """IoU = 交集 / 并集。"""  # 指标说明
    intersection = bbox_intersection(box_a, box_b)  # 交集
    union = bbox_area(box_a) + bbox_area(box_b) - intersection  # 并集
    return intersection / union.clamp_min(1e-9)  # 数值稳定


def bbox_ioc(box_a: torch.Tensor, box_b: torch.Tensor) -> torch.Tensor:  # 交集占较小框比例
    """IoC = 交集 / min(area_a, area_b)，衡量小框被覆盖的比例。"""  # 指标说明
    intersection = bbox_intersection(box_a, box_b)  # 交集
    smaller = torch.minimum(bbox_area(box_a), bbox_area(box_b))  # 较小框面积
    return intersection / smaller.clamp_min(1e-9)  # 数值稳定


def point_in_bbox(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:  # 点击点是否落在框内
    """points (...,2) 与 boxes (...,4) 逐元素判断；边界算命中。"""  # 命中说明
    inside_x = (points[..., 0] >= boxes[..., 0]) & (points[..., 0] <= boxes[..., 2])  # x 在区间内
    inside_y = (points[..., 1] >= boxes[..., 1]) & (points[..., 1] <= boxes[..., 3])  # y 在区间内
    return inside_x & inside_y  # 布尔掩码


def serialize_click(point: torch.Tensor, width: int | float, height: int | float, num_bins: int = 1000) -> list[str]:  # 点击坐标 -> token 序列
    """把像素点击点归一化后离散到 num_bins 网格，输出 3 个动作 token。"""  # 序列化说明
    normalized = normalize_point(point, width, height).clamp(0.0, 1.0 - 1e-6)  # 归一化并防止取到上界
    bins = (normalized * num_bins).long()  # 离散 bin 下标
    tokens = ["<|click|>", f"<|x_{int(bins[0])}|>", f"<|y_{int(bins[1])}|>"]  # 动作 token 序列
    return tokens  # 返回 token 列表


def parse_click_tokens(tokens: list[str], width: int | float, height: int | float, num_bins: int = 1000) -> torch.Tensor:  # token 序列 -> 点击坐标
    """把 x/y token 解离散成 bin 中心并反归一化回像素坐标。"""  # 反序列化说明
    values = {}  # 存放 x/y 下标
    for token in tokens:  # 遍历 token
        if token.startswith("<|x_"):  # x token
            values["x"] = int(token[len("<|x_") : -len("|>")])  # 解析 x 下标
        elif token.startswith("<|y_"):  # y token
            values["y"] = int(token[len("<|y_") : -len("|>")])  # 解析 y 下标
    center = torch.tensor([(values["x"] + 0.5) / num_bins, (values["y"] + 0.5) / num_bins], dtype=torch.float32)  # bin 中心归一化坐标
    return denormalize_point(center, width, height)  # 返回像素坐标


def render_ui_pil(elements: list[dict], size: int = IMAGE_SIZE) -> torch.Tensor:  # 用 PIL 画合成界面
    """按控件记录画按钮/输入框/图标，返回 (3,S,S) 浮点图像。"""  # 渲染说明
    image = Image.new("RGB", (size, size), (245, 245, 245))  # 浅灰背景
    draw = ImageDraw.Draw(image)  # 画笔
    draw.rectangle([0, 0, size, int(0.12 * size)], fill=(40, 44, 60))  # 顶部栏
    for element in elements:  # 逐个控件
        x0, y0, x1, y1 = element["bbox"]  # 像素框
        color = tuple(element["color"])  # 颜色
        if element["type_id"] == 0:  # 按钮
            draw.rounded_rectangle([x0, y0, x1, y1], radius=max(2, int(0.05 * size)), fill=color)  # 圆角矩形
        elif element["type_id"] == 1:  # 输入框
            draw.rectangle([x0, y0, x1, y1], fill=(252, 252, 252), outline=color, width=2)  # 白底彩边
        else:  # 图标
            draw.ellipse([x0, y0, x1, y1], fill=color)  # 圆形
    array = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(size, size, 3)  # HWC uint8
    return array.permute(2, 0, 1).float() / 255.0  # (3,S,S) 归一化浮点


def render_ui_torch(elements: list[dict], size: int = IMAGE_SIZE) -> torch.Tensor:  # 用 torch 合成图像回退
    """无 PIL 时用像素掩码画控件，返回 (3,S,S) 浮点图像。"""  # 渲染说明
    image = torch.full((3, size, size), 0.96)  # 浅灰背景
    coords = torch.arange(size, dtype=torch.float32)  # 像素坐标
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")  # (S,S) 网格
    bar = yy < 0.12 * size  # 顶部栏掩码
    image[:, bar] = torch.tensor([40.0, 44.0, 60.0])[:, None] / 255.0  # 深色顶部栏
    for element in elements:  # 逐个控件
        x0, y0, x1, y1 = element["bbox"]  # 像素框
        color = torch.tensor(element["color"], dtype=torch.float32) / 255.0  # 归一化颜色
        if element["type_id"] == 2:  # 图标用圆形
            radius = min(x1 - x0, y1 - y0) / 2.0  # 半径
            center_x = (x0 + x1) / 2.0  # 圆心 x
            center_y = (y0 + y1) / 2.0  # 圆心 y
            mask = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius ** 2  # 圆形掩码
        else:  # 按钮和输入框用矩形
            mask = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)  # 矩形掩码
        image[:, mask] = color[:, None]  # 填色
    return image  # (3,S,S) 浮点


def render_ui(elements: list[dict], size: int = IMAGE_SIZE) -> torch.Tensor:  # 渲染入口
    """PIL 可用时用 PIL，否则回退到 torch。"""  # 渲染说明
    if HAS_PIL:  # PIL 可用
        return render_ui_pil(elements, size)  # PIL 路径
    return render_ui_torch(elements, size)  # torch 回退路径


def sample_ui_elements(generator: torch.Generator, size: int = IMAGE_SIZE) -> list[dict]:  # 生成一个界面的 4 个控件
    """在 2x2 网格上放置 4 个颜色互不相同的控件，返回带像素框的列表。"""  # 布局说明
    color_order = torch.randperm(len(COLORS), generator=generator)[:NUM_ELEMENTS]  # 每种颜色恰好出现一次
    types = torch.randint(0, len(TYPES), (NUM_ELEMENTS,), generator=generator)  # 每个控件随机类型
    centers = ((0.25, 0.32), (0.75, 0.32), (0.25, 0.72), (0.75, 0.72))  # 2x2 布局格中心
    sizes = ((0.30, 0.16), (0.32, 0.14), (0.20, 0.20))  # 各类型的宽高比例
    elements = []  # 控件列表
    for slot in range(NUM_ELEMENTS):  # 逐个格子放置
        type_id = int(types[slot])  # 当前控件类型
        color_id = int(color_order[slot])  # 当前控件颜色
        jitter = (torch.rand(2, generator=generator) - 0.5) * 0.10 * size  # 随机小抖动
        center_x = centers[slot][0] * size + float(jitter[0])  # 控件中心 x
        center_y = centers[slot][1] * size + float(jitter[1])  # 控件中心 y
        width = sizes[type_id][0] * size  # 控件宽
        height = sizes[type_id][1] * size  # 控件高
        x0 = max(0.0, center_x - width / 2.0)  # 左边界
        y0 = max(0.0, center_y - height / 2.0)  # 上边界
        x1 = min(float(size), center_x + width / 2.0)  # 右边界
        y1 = min(float(size), center_y + height / 2.0)  # 下边界
        element = {"type_id": type_id, "color_id": color_id, "bbox": (x0, y0, x1, y1), "color": COLORS[color_id]}  # 控件记录
        elements.append(element)  # 加入列表
    return elements  # 返回 4 个控件


def make_gui_dataset(n: int, image_size: int = IMAGE_SIZE, seed: int = 0) -> dict:  # 生成合成 GUI grounding 数据
    """每张图含 4 个颜色各异的控件，指令是目标颜色的 one-hot，标签是目标中心与目标框。"""  # 数据说明
    generator = torch.Generator().manual_seed(seed)  # 固定数据种子
    images = torch.zeros(n, 3, image_size, image_size)  # 预分配图像
    instructions = torch.zeros(n, NUM_INSTRUCTIONS)  # 指令 one-hot
    targets = torch.zeros(n, 2)  # 目标中心（归一化）
    boxes = torch.zeros(n, 4)  # 目标框（归一化）
    for i in range(n):  # 逐个样本生成
        elements = sample_ui_elements(generator, image_size)  # 随机界面
        target_index = int(torch.randint(0, NUM_ELEMENTS, (1,), generator=generator))  # 随机选目标控件
        element = elements[target_index]  # 目标控件
        images[i] = render_ui(elements, image_size)  # 渲染图像
        instructions[i, element["color_id"]] = 1.0  # 指令 one-hot（目标颜色）
        x0, y0, x1, y1 = element["bbox"]  # 目标框
        boxes[i] = torch.tensor([x0, y0, x1, y1]) / image_size  # 归一化框
        targets[i] = torch.tensor([(x0 + x1) / 2.0, (y0 + y1) / 2.0]) / image_size  # 归一化中心
    data = {"images": images, "instructions": instructions, "targets": targets, "boxes": boxes}  # 打包
    return data  # 返回数据字典


class GroundingNet(nn.Module):  # 图像+指令 -> 点击坐标
    def __init__(self, mode: str = "continuous", grid: int = 8, hidden: int = 128) -> None:  # 配置 grounding 头
        super().__init__()  # 初始化父类
        self.mode = mode  # continuous 或 grid
        self.grid = grid  # 网格分类的分辨率
        self.encoder = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2), nn.Flatten())  # 48x48 -> 128 维
        self.fuse = nn.Sequential(nn.Linear(128 + NUM_INSTRUCTIONS, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())  # 融合图像与指令
        out_dim = 2 if mode == "continuous" else grid * grid  # 输出维度
        self.head = nn.Linear(hidden, out_dim)  # 输出层

    def forward(self, image: torch.Tensor, instruction: torch.Tensor) -> torch.Tensor:  # 前向
        """continuous 返回 (B,2) 归一化坐标；grid 返回 (B,G,G) logits。"""  # 形状说明
        features = self.encoder(image)  # (B,128)
        hidden = self.fuse(torch.cat([features, instruction], dim=1))  # (B,hidden)
        output = self.head(hidden)  # (B,out_dim)
        if self.mode == "continuous":  # 连续回归用 sigmoid 限定到 [0,1]
            return torch.sigmoid(output)  # (B,2)
        return output.view(-1, self.grid, self.grid)  # (B,G,G)


def point_to_grid_label(points: torch.Tensor, grid: int) -> torch.Tensor:  # 归一化点 -> 网格类别
    """把 (N,2) 归一化点击坐标量化成 grid*grid 类别。"""  # 标签说明
    columns = (points[:, 0] * grid).long().clamp(0, grid - 1)  # x 所在列
    rows = (points[:, 1] * grid).long().clamp(0, grid - 1)  # y 所在行
    return rows * grid + columns  # 行优先类别编号


def grid_to_point(logits: torch.Tensor, grid: int) -> torch.Tensor:  # 网格 logits -> 归一化点
    """取 argmax 网格并用格中心作为点击坐标。"""  # 解码说明
    index = logits.flatten(1).argmax(dim=1)  # 最大概率网格
    columns = index % grid  # 列
    rows = index // grid  # 行
    return torch.stack([(columns.float() + 0.5) / grid, (rows.float() + 0.5) / grid], dim=1)  # (N,2) 格中心


@torch.no_grad()  # 评估不需要梯度
def predict_points(model: GroundingNet, images: torch.Tensor, instructions: torch.Tensor) -> torch.Tensor:  # 预测归一化点击点
    """连续头直接输出，网格头解码为格中心。"""  # 预测说明
    output = model(images, instructions)  # 模型输出
    if model.mode == "continuous":  # 连续回归
        return output  # (N,2)
    return grid_to_point(output, model.grid)  # (N,2) 网格中心


@torch.no_grad()  # 评估不需要梯度
def click_metrics(model: GroundingNet, data: dict, image_size: int = IMAGE_SIZE) -> dict:  # 命中率与像素误差
    """计算 point-in-bbox 命中率以及预测点到目标中心的像素误差。"""  # 指标说明
    points = predict_points(model, data["images"], data["instructions"])  # (N,2) 归一化预测点
    hits = point_in_bbox(points, data["boxes"]).float().mean().item()  # 命中率
    errors_px = (points - data["targets"]).norm(dim=1) * image_size  # 像素误差
    metrics = {"hit": hits, "mean_px": errors_px.mean().item(), "median_px": errors_px.median().item()}  # 汇总
    return metrics  # 返回指标


def total_params(model: nn.Module) -> int:  # 统计参数量
    """返回可训练参数总数。"""  # 参数量说明
    return sum(parameter.numel() for parameter in model.parameters())  # 累加
