"""Train MoonViT style 2D-RoPE model on square and non-square CIFAR inputs."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵和插值
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniKimiVL  # 本目录模型


def train_epoch(model: torch.nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device):  # 训练一个 epoch
    model.train()  # 训练模式
    loss_sum = 0.0  # 总 loss
    seen = 0  # 样本数
    for images, labels in loader:  # 遍历 batch
        images = images.to(device)  # 上设备
        labels = labels.to(device)  # 上设备
        logits = model(images)  # 前向
        loss = F.cross_entropy(logits, labels)  # 交叉熵
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向
        optimizer.step()  # 更新
        loss_sum += loss.item() * labels.size(0)  # 累加
        seen += labels.size(0)  # 累计
    return loss_sum / seen  # 平均 loss


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device):  # 计算 loss 与 accuracy
    model.eval()  # 评估模式
    loss_sum = 0.0  # 总 loss
    correct = 0  # 正确数
    total = 0  # 样本数
    with torch.no_grad():  # 关闭梯度
        for images, labels in loader:  # 逐 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            logits = model(images)  # 前向
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()  # 当前 batch loss
            correct += (logits.argmax(dim=1) == labels).sum().item()  # 命中
            total += labels.size(0)  # 样本数
    return loss_sum / total, correct / total  # 平均 loss、accuracy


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
    train_labels = payload["train_labels"]  # 标签
    test_labels = payload["test_labels"]  # 标签
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train_images = (train_images - mean) / std  # 标准化
    test_images = (test_images - mean) / std  # 标准化
    train_rect = F.interpolate(train_images, size=(24, 32), mode="bilinear", align_corners=False)  # 24x32 训练
    test_rect = F.interpolate(test_images, size=(24, 32), mode="bilinear", align_corners=False)  # 24x32 测试

    loader32 = DataLoader(TensorDataset(train_images, train_labels), batch_size=64, shuffle=True, num_workers=0)  # 32
    loader24 = DataLoader(TensorDataset(train_rect, train_labels), batch_size=64, shuffle=True, num_workers=0)  # 24x32
    test32 = DataLoader(TensorDataset(test_images, test_labels), batch_size=128, shuffle=False, num_workers=0)  # 32 测试
    test24 = DataLoader(TensorDataset(test_rect, test_labels), batch_size=128, shuffle=False, num_workers=0)  # 24x32 测试

    model = MiniKimiVL(num_classes=10, d_model=64, n_heads=4, n_layers=2).to(device)  # 构建 2D RoPE 模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,} rope=2d head_dim=16")  # 模型信息

    started = time.perf_counter()  # 计时
    for epoch in range(1, 11):  # 10 个 epoch
        loss32 = train_epoch(model, loader32, optimizer, device)  # 32x32
        loss24 = train_epoch(model, loader24, optimizer, device)  # 24x32
        _, acc32 = evaluate(model, test32, device)  # 测试 32
        _, acc24 = evaluate(model, test24, device)  # 测试 24x32
        print(f"epoch={epoch:02d} loss32={loss32:.4f} loss24x32={loss24:.4f} acc32={acc32:.4f} acc24x32={acc24:.4f}")  # 输出

    elapsed = time.perf_counter() - started  # 耗时
    _, acc32 = evaluate(model, test32, device)  # 最终
    _, acc24 = evaluate(model, test24, device)  # 最终
    print(f"final acc32={acc32:.4f} acc24x32={acc24:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
