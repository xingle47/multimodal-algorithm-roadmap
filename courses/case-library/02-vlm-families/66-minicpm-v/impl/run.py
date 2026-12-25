"""Train MiniCPM-V style perceiver resamplers with 4/16/64 query tokens."""

from __future__ import annotations  # 允许延迟类型注解
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniCPMV  # 本目录核心


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device):  # 计算 loss 与 accuracy
    model.eval()  # 评估模式
    total_loss = 0.0  # 总 loss
    correct = 0  # 正确数
    total = 0  # 总数
    with torch.no_grad():  # 关闭梯度
        for images, labels in loader:  # 逐 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            logits = model(images)  # 前向
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()  # 当前 batch loss
            correct += (logits.argmax(dim=1) == labels).sum().item()  # 命中数
            total += labels.size(0)  # 样本数
    return total_loss / total, correct / total  # 平均 loss、accuracy


def train_one(grid_size: int, train_loader: DataLoader, test_loader: DataLoader, device: torch.device, epochs: int = 8):  # 训练一个 query 预算
    torch.manual_seed(1337)  # 固定种子
    queries = grid_size ** 2  # query token 数
    model = MiniCPMV(num_classes=10, grid_size=grid_size, d_model=64, n_heads=4).to(device)  # 构建模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"config grid_size={grid_size} queries={queries} params={params:,}")  # 配置
    started = time.perf_counter()  # 计时
    for epoch in range(1, epochs + 1):  # 逐 epoch
        model.train()  # 训练模式
        for images, labels in train_loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            logits = model(images)  # 前向
            loss = F.cross_entropy(logits, labels)  # 交叉熵
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            optimizer.step()  # 更新
        test_loss, test_acc = evaluate(model, test_loader, device)  # 测试
        print(f"queries={queries} epoch={epoch:02d} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")  # 输出
    elapsed = time.perf_counter() - started  # 耗时
    test_loss, test_acc = evaluate(model, test_loader, device)  # 最终评估
    print(f"final queries={queries} test_loss={test_loss:.4f} test_acc={test_acc:.4f} elapsed={elapsed:.2f}s")  # 总结
    return queries, params, test_acc  # 返回汇总


def main() -> None:  # 主实验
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
    train_loader = DataLoader(TensorDataset(train_images, train_labels), batch_size=64, shuffle=True, num_workers=0)  # 训练
    test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=128, shuffle=False, num_workers=0)  # 测试

    results = []  # 汇总
    for grid_size in (2, 4, 8):  # 3 种 query 预算
        results.append(train_one(grid_size, train_loader, test_loader, device, epochs=8))  # 训练
    print("summary:")  # 汇总标题
    for queries, params, test_acc in results:  # 打印汇总
        print(f"queries={queries} params={params:,} test_acc={test_acc:.4f}")  # 结果行


if __name__ == "__main__":  # 直接执行
    main()  # 开始
