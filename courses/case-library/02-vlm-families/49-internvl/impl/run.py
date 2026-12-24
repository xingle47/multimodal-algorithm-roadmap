"""Compare two vision-encoder widths for the tiny InternVL lab.

Run from the repository root:
    .venv\\Scripts\\python courses\\15-internvl\\impl\\run.py
"""

from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 批处理

from core import MiniInternVL  # 本目录模型


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device):  # 计算 loss 与 accuracy
    model.eval()  # 评估模式
    total_loss = 0.0  # 总 loss
    correct = 0  # 正确数
    total = 0  # 样本数
    with torch.no_grad():  # 不记录梯度
        for images, labels in loader:  # 逐 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            logits = model(images)  # 前向
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()  # 当前 batch loss
            correct += (logits.argmax(dim=1) == labels).sum().item()  # 命中数
            total += labels.size(0)  # 样本数
    return total_loss / total, correct / total  # 平均 loss、准确率


def train_one(width: int, train_loader: DataLoader, test_loader: DataLoader, device: torch.device, epochs: int = 12):  # 训练一个宽度配置
    torch.manual_seed(1337)  # 每种配置使用相同随机种子
    model = MiniInternVL(num_classes=10, width=width, n_heads=4, num_queries=8).to(device)  # 构建模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"config width={width} d_model={width * 4} params={params:,}")  # 配置信息

    started = time.perf_counter()  # 计时
    for epoch in range(1, epochs + 1):  # 逐 epoch
        model.train()  # 训练模式
        running_loss = 0.0  # epoch loss
        seen = 0  # 样本数
        for images, labels in train_loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            logits = model(images)  # 前向
            loss = F.cross_entropy(logits, labels)  # 交叉熵
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向传播
            optimizer.step()  # 更新
            running_loss += loss.item() * labels.size(0)  # 累加
            seen += labels.size(0)  # 累计
        train_loss = running_loss / seen  # 平均训练 loss
        test_loss, test_acc = evaluate(model, test_loader, device)  # 测试
        print(f"width={width} epoch={epoch:02d} train_loss={train_loss:.4f} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")  # 输出

    test_loss, test_acc = evaluate(model, test_loader, device)  # 最终评估
    elapsed = time.perf_counter() - started  # 耗时
    print(f"final width={width} test_loss={test_loss:.4f} test_acc={test_acc:.4f} elapsed={elapsed:.2f}s")  # 结果
    return width, params, test_loss, test_acc, elapsed  # 返回汇总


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

    train_loader = DataLoader(  # 训练加载器
        TensorDataset(train_images, train_labels),  # 训练集
        batch_size=64,  # 批大小
        shuffle=True,  # 打乱
        num_workers=0,  # Windows 单进程
    )  # 结束
    test_loader = DataLoader(  # 测试加载器
        TensorDataset(test_images, test_labels),  # 测试集
        batch_size=128,  # 评估批大小
        shuffle=False,  # 不打乱
    )  # 结束

    print(f"device={device} train={tuple(train_images.shape)} test={tuple(test_images.shape)}")  # 数据形状
    results = [train_one(width, train_loader, test_loader, device, epochs=12) for width in (16, 32)]  # 比较两个宽度
    print("summary:")  # 汇总标题
    for width, params, test_loss, test_acc, elapsed in results:  # 逐项打印
        print(f"width={width} params={params:,} test_loss={test_loss:.4f} test_acc={test_acc:.4f} elapsed={elapsed:.2f}s")  # 汇总行


if __name__ == "__main__":  # 直接执行
    main()  # 开始
