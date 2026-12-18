"""Train the tiny LLaVA-style linear-projector model on CIFAR-10.

Run from the repository root:
    .venv\\Scripts\\python courses\\08-llava\\impl\\run.py
"""

from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniLLaVA  # 本目录模型


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device):  # 评估 loss 与 accuracy
    model.eval()  # 评估模式
    total_loss = 0.0  # 总 loss
    correct = 0  # 正确数
    total = 0  # 总样本数
    with torch.no_grad():  # 不记录梯度
        for images, labels in loader:  # 遍历 batch
            images = images.to(device)  # 图像上设备
            labels = labels.to(device)  # 标签上设备
            logits = model(images)  # 前向
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()  # 当前 batch 总 loss
            correct += (logits.argmax(dim=1) == labels).sum().item()  # 正确数
            total += labels.size(0)  # 累计样本数
    return total_loss / total, correct / total  # 平均 loss、准确率


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 选择设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 小数据集
    if not data_path.exists():  # 检查数据
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 数据准备提示
    payload = torch.load(data_path, weights_only=True)  # 读取数据
    train_images = payload["train_images"].float() / 255.0  # 转浮点
    test_images = payload["test_images"].float() / 255.0  # 测试图像
    train_labels = payload["train_labels"]  # 训练标签
    test_labels = payload["test_labels"]  # 测试标签
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train_images = (train_images - mean) / std  # 标准化训练
    test_images = (test_images - mean) / std  # 标准化测试

    train_loader = DataLoader(  # 训练加载器
        TensorDataset(train_images, train_labels),  # 训练集
        batch_size=64,  # 批大小
        shuffle=True,  # 打乱
        num_workers=0,  # Windows 单进程
    )  # 结束训练加载器
    test_loader = DataLoader(  # 测试加载器
        TensorDataset(test_images, test_labels),  # 测试集
        batch_size=128,  # 评估批大小
        shuffle=False,  # 不打乱
    )  # 结束测试加载器

    model = MiniLLaVA(num_classes=10, feature_dim=128, llm_dim=64).to(device)  # 构建线性 projector 模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # AdamW
    epochs = 15  # 训练轮数
    params = sum(p.numel() for p in model.parameters())  # 参数量

    print(f"device={device} train={tuple(train_images.shape)} test={tuple(test_images.shape)}")  # 数据形状
    print(f"params={params:,} projector=linear 128->64")  # 参数量和 projector 类型
    x, y = next(iter(train_loader))  # 一个 batch
    print(f"batch x={tuple(x.shape)} y={tuple(y.shape)}")  # 输入检查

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
        print(f"epoch={epoch:02d} train_loss={train_loss:.4f} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")  # 输出

    test_loss, test_acc = evaluate(model, test_loader, device)  # 最终评估
    elapsed = time.perf_counter() - started  # 耗时
    print(f"final test_loss={test_loss:.4f} test_acc={test_acc:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接运行
    main()  # 开始
