"""Train the tiny InternVL3 V2PE model on two resolutions.

Run from the repository root:
    .venv\\Scripts\\python courses\\18-internvl3\\impl\\run.py
"""

from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵与插值
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniInternVL3  # 本目录模型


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
        loss.backward()  # 反向传播
        optimizer.step()  # 更新
        loss_sum += loss.item() * labels.size(0)  # 累加
        seen += labels.size(0)  # 累计
    return loss_sum / seen  # 平均 loss


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device):  # 计算 loss 与 accuracy
    model.eval()  # 评估模式
    loss_sum = 0.0  # 总 loss
    correct = 0  # 正确数
    total = 0  # 总数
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
    train_images = payload["train_images"].float() / 255.0  # 32x32 训练图
    test_images = payload["test_images"].float() / 255.0  # 32x32 测试图
    train_labels = payload["train_labels"]  # 标签
    test_labels = payload["test_labels"]  # 标签
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train32 = (train_images - mean) / std  # 标准化 32
    test32 = (test_images - mean) / std  # 标准化 32
    train16 = F.interpolate(train32, size=(16, 16), mode="bilinear", align_corners=False)  # 下采样到 16
    test16 = F.interpolate(test32, size=(16, 16), mode="bilinear", align_corners=False)  # 下采样到 16

    train32_loader = DataLoader(TensorDataset(train32, train_labels), batch_size=64, shuffle=True, num_workers=0)  # 32 训练
    train16_loader = DataLoader(TensorDataset(train16, train_labels), batch_size=64, shuffle=True, num_workers=0)  # 16 训练
    test32_loader = DataLoader(TensorDataset(test32, test_labels), batch_size=128, shuffle=False, num_workers=0)  # 32 测试
    test16_loader = DataLoader(TensorDataset(test16, test_labels), batch_size=128, shuffle=False, num_workers=0)  # 16 测试

    model = MiniInternVL3(num_classes=10, d_model=64, n_heads=4, n_layers=2).to(device)  # 构建 V2PE 模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    epochs = 10  # 训练轮数
    params = sum(p.numel() for p in model.parameters())  # 参数量

    print(f"device={device} train32={tuple(train32.shape)} train16={tuple(train16.shape)}")  # 数据形状
    print(f"params={params:,} V2PE=normalized_2d_sinusoidal")  # 模型信息

    started = time.perf_counter()  # 计时
    for epoch in range(1, epochs + 1):  # 逐 epoch
        loss32 = train_epoch(model, train32_loader, optimizer, device)  # 32 分辨率训练
        loss16 = train_epoch(model, train16_loader, optimizer, device)  # 16 分辨率训练
        _, acc32 = evaluate(model, test32_loader, device)  # 32 测试
        _, acc16 = evaluate(model, test16_loader, device)  # 16 测试
        print(f"epoch={epoch:02d} loss32={loss32:.4f} loss16={loss16:.4f} acc32={acc32:.4f} acc16={acc16:.4f}")  # 输出

    test_loss, test_acc = evaluate(model, test32_loader, device)  # 最终 32 评估
    test_loss16, test_acc16 = evaluate(model, test16_loader, device)  # 最终 16 评估
    elapsed = time.perf_counter() - started  # 耗时
    print(f"final acc32={test_acc:.4f} acc16={test_acc16:.4f} loss32={test_loss:.4f} loss16={test_loss16:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
