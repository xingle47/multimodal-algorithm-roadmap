"""合成 GUI grounding：坐标归一化、bbox IoC/IoU、动作 token 与网格/连续点击头对照。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改模块搜索路径
import time  # 计时
from pathlib import Path  # 解析脚本位置

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从同目录导入 core

import torch  # 导入 PyTorch
import torch.nn.functional as F  # 损失函数

from core import (  # 导入本目录实现
    HAS_PIL,  # PIL 是否可用
    IMAGE_SIZE,  # 图像边长
    GroundingNet,  # grounding 头
    bbox_ioc,  # 交集占较小框比例
    bbox_iou,  # 交并比
    click_metrics,  # 点击指标
    denormalize_point,  # 坐标反归一化
    make_gui_dataset,  # 合成数据的入口
    normalize_point,  # 坐标归一化
    parse_click_tokens,  # token 反序列化
    point_in_bbox,  # 点是否在框内
    point_to_grid_label,  # 点 -> 网格标签
    serialize_click,  # 点击 token 序列化
    total_params,  # 参数量
)  # 结束导入


def move_batch(data: dict, device: torch.device) -> dict:  # 把数据字典中的张量搬到设备
    """返回搬到目标设备的新字典。"""  # 工具说明
    moved = {}  # 新字典
    for key, value in data.items():  # 遍历字段
        moved[key] = value.to(device) if torch.is_tensor(value) else value  # 只搬张量
    return moved  # 返回新字典


def train_grounding(data: dict, mode: str, grid: int, steps: int = 2000, batch_size: int = 64, seed: int = 0, device: torch.device = torch.device("cpu")) -> tuple[GroundingNet, float]:  # 训练 grounding 头
    """连续回归用 MSE，网格分类用交叉熵，返回模型和末步 loss。"""  # 训练说明
    torch.manual_seed(seed)  # 固定参数初始化
    model = GroundingNet(mode=mode, grid=grid).to(device)  # 构造模型
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)  # Adam 优化器
    n = data["images"].size(0)  # 样本数
    loss = torch.tensor(0.0)  # 占位 loss
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, n, (batch_size,), device=device)  # 随机 batch
        output = model(data["images"][index], data["instructions"][index])  # 预测点击
        if mode == "continuous":  # 连续坐标回归
            loss = F.mse_loss(output, data["targets"][index])  # 归一化坐标 MSE
        else:  # 网格分类
            labels = point_to_grid_label(data["targets"][index], grid)  # (B,) 网格类别
            loss = F.cross_entropy(output.reshape(-1, grid * grid), labels)  # CE 损失
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
    return model, loss.item()  # 返回模型和末步 loss


def main() -> None:  # 主实验
    """合成 UI 上的点击头对照实验。"""  # 实验说明
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    start_time = time.perf_counter()  # 开始计时
    print(f"device={device} image_size={IMAGE_SIZE} renderer={'pil' if HAS_PIL else 'torch'}")  # 打印渲染器
    train_data = move_batch(make_gui_dataset(1536, seed=0), device)  # 合成训练集
    eval_data = move_batch(make_gui_dataset(256, seed=1), device)  # 合成评估集
    print(f"train images={tuple(train_data['images'].shape)} instructions={tuple(train_data['instructions'].shape)} eval_n={eval_data['images'].size(0)}")  # 打印形状

    point = torch.tensor([320.0, 180.0], device=device)  # 示例屏幕像素点 (1280x720)
    normalized = normalize_point(point, 1280, 720)  # 归一化
    restored = denormalize_point(normalized, 1280, 720)  # 反归一化
    print(f"norm={[round(value, 4) for value in normalized.tolist()]} denorm={[round(value, 2) for value in restored.tolist()]}")  # 打印往返
    tokens = serialize_click(torch.tensor([640.0, 360.0], device=device), 1280, 720)  # 点击 token
    parsed = parse_click_tokens(tokens, 1280, 720)  # 反序列化
    print(f"click_tokens={tokens} parsed={[round(value, 2) for value in parsed.tolist()]}")  # 打印 token 往返
    box_a = torch.tensor([[10.0, 10.0, 50.0, 50.0]], device=device)  # 示例框 A
    box_b = torch.tensor([[20.0, 20.0, 60.0, 60.0]], device=device)  # 示例框 B
    hit = point_in_bbox(torch.tensor([[30.0, 30.0]], device=device), box_a)  # 点 (30,30) 是否在 A 内
    print(f"bbox IoU={bbox_iou(box_a, box_b).item():.4f} IoC={bbox_ioc(box_a, box_b).item():.4f} point_in_bbox={bool(hit.item())}")  # 打印 bbox 指标

    configs = [("continuous", 0), ("grid_4", 4), ("grid_8", 8), ("grid_16", 16)]  # 连续与不同网格分辨率
    for name, grid in configs:  # 逐个训练与评估
        mode = "continuous" if grid == 0 else "grid"  # 头类型
        model, final_loss = train_grounding(train_data, mode, grid if grid > 0 else 8, device=device)  # 训练
        metrics = click_metrics(model, eval_data)  # 点击指标
        print(f"{name:10s} params={total_params(model):6d} loss={final_loss:.4f} hit_rate={metrics['hit']:.3f} mean_px={metrics['mean_px']:.2f} median_px={metrics['median_px']:.2f}")  # 打印结果
    print(f"elapsed={time.perf_counter() - start_time:.2f}s")  # 打印耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
