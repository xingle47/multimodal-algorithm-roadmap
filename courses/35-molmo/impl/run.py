"""Train Molmo-style pointing heads on CIFAR pseudo-point targets."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 损失
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import PointingNet  # 本目录模型


def top_bright_centroid(images: torch.Tensor) -> torch.Tensor:  # 取最亮 10% 像素的质心
    B, C, H, W = images.shape  # 解包
    brightness = images.mean(dim=1)  # (B,H,W)
    k = max(1, (H * W) // 10)  # 前 10% 像素数
    _, indices = torch.topk(brightness.flatten(1), k=k, dim=1)  # 最亮像素下标
    rows = indices // W  # 行坐标
    cols = indices % W  # 列坐标
    y = rows.float().mean(dim=1) / (H - 1)  # 归一化 y
    x = cols.float().mean(dim=1) / (W - 1)  # 归一化 x
    return torch.stack([x, y], dim=1)  # (B,2)


def grid_labels(points: torch.Tensor, grid_size: int) -> torch.Tensor:  # 坐标转网格类别
    col = (points[:, 0] * grid_size).long().clamp(0, grid_size - 1)  # 列 bin
    row = (points[:, 1] * grid_size).long().clamp(0, grid_size - 1)  # 行 bin
    return row * grid_size + col  # 类别 id


def eval_error(model: PointingNet, images: torch.Tensor, points: torch.Tensor, device: torch.device):  # 评估坐标误差
    model.eval()  # 评估模式
    preds = []  # 预测坐标
    with torch.no_grad():  # 关闭梯度
        for start in range(0, images.size(0), 128):  # 分批
            batch = images[start : start + 128].to(device)  # 上设备
            output = model(batch)  # 前向
            if model.mode == "grid":  # 网格模式转坐标
                output = model.grid_to_coord(output)  # (B,2)
            preds.append(output)  # 保存
    pred = torch.cat(preds, dim=0)  # (N,2)
    target = points.to(device)  # 目标
    norm_error = (pred - target).norm(dim=1).mean().item()  # 归一化坐标欧氏误差
    return norm_error, norm_error * 32.0  # 归一化、像素误差


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 数据
    if not data_path.exists():  # 检查
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 提示
    payload = torch.load(data_path, weights_only=True)  # 读取
    train_images = payload["train_images"].float() / 255.0  # 转浮点
    test_images = payload["test_images"].float() / 255.0  # 测试
    train_points = top_bright_centroid(train_images)  # 训练伪点
    test_points = top_bright_centroid(test_images)  # 测试伪点
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train_images = (train_images - mean) / std  # 标准化
    test_images = (test_images - mean) / std  # 标准化
    print(f"device={device} target_mean=({train_points[:,0].mean():.3f},{train_points[:,1].mean():.3f}) target_std=({train_points[:,0].std():.3f},{train_points[:,1].std():.3f})")  # 伪点统计

    grid_size = 16  # 网格边长
    for mode in ("reg", "grid"):  # 两种 pointing 头
        torch.manual_seed(1337)  # 固定种子
        model = PointingNet(mode=mode, grid_size=grid_size).to(device)  # 模型
        params = sum(p.numel() for p in model.parameters())  # 参数量
        if mode == "reg":  # 回归目标
            train_targets = train_points  # 坐标
        else:  # 网格目标
            train_targets = grid_labels(train_points, grid_size)  # 类别 id
        loader = DataLoader(TensorDataset(train_images, train_targets), batch_size=64, shuffle=True, num_workers=0)  # 训练
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
        started = time.perf_counter()  # 计时
        for epoch in range(1, 9):  # 8 个 epoch
            model.train()  # 训练模式
            for images, targets in loader:  # 遍历 batch
                images = images.to(device)  # 上设备
                targets = targets.to(device)  # 上设备
                output = model(images)  # 前向
                if mode == "reg":  # 回归
                    loss = F.mse_loss(output, targets)  # MSE
                else:  # 分类
                    loss = F.cross_entropy(output, targets)  # CE
                optimizer.zero_grad(set_to_none=True)  # 清空梯度
                loss.backward()  # 反向
                optimizer.step()  # 更新
            norm_error, pixel_error = eval_error(model, test_images, test_points, device)  # 测试
            print(f"mode={mode} epoch={epoch:02d} norm_error={norm_error:.4f} pixel_error={pixel_error:.2f}")  # 输出
        elapsed = time.perf_counter() - started  # 耗时
        print(f"RESULT mode={mode} grid={grid_size} params={params:,} norm_error={norm_error:.4f} pixel_error={pixel_error:.2f} elapsed={elapsed:.2f}s")  # 汇总


if __name__ == "__main__":  # 直接执行
    main()  # 开始
