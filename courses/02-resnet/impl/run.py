"""Train MiniResNet on a tiny CIFAR-10 subset.

Run from the repository root:
    .venv\\Scripts\\python courses\\02-resnet\\impl\\run.py
"""

from pathlib import Path  # 用于定位仓库根目录和数据文件
import time  # 用于计算训练耗时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 函数式损失函数
from torch.utils.data import DataLoader, TensorDataset  # DataLoader 负责批量、打乱、迭代

from core import MiniResNet  # 导入同目录的最小 ResNet 实现


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device):  # 在给定数据集上评估 loss 和 accuracy
    model.eval()  # 切到评估模式，BatchNorm 使用运行统计量，不更新统计量
    total_loss = 0.0  # 累加每个样本的 loss
    correct = 0  # 累加预测正确的样本数
    total = 0  # 累加样本总数
    with torch.no_grad():  # 评估不需要梯度
        for images, labels in loader:  # 逐 batch 迭代
            images = images.to(device)  # 图像移到 GPU/CPU
            labels = labels.to(device)  # 标签移到同一设备
            logits = model(images)  # 前向传播，得到 (B, num_classes)
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()  # reduction=sum 得到该 batch 的总 loss
            correct += (logits.argmax(dim=1) == labels).sum().item()  # argmax 取最大 logits 的类别，再与标签比较
            total += labels.size(0)  # batch 的样本数
    return total_loss / total, correct / total  # 平均 loss、准确率


def main() -> None:  # 主实验流程
    torch.manual_seed(1337)  # 固定随机种子，让初始化和打乱可复现
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    root = Path(__file__).resolve().parents[3]  # run.py 往上 3 层是仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # prepare_datasets.py 生成的本地小数据集
    if not data_path.exists():  # 数据缺失时给出明确命令
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 数据缺失时尽早报错，避免后面读取失败

    payload = torch.load(data_path, weights_only=True)  # 读取张量字典；weights_only=True 只加载安全的基础类型
    train_images = payload["train_images"].float() / 255.0  # 变成 [0,1] 浮点数，保留 NCHW 形状
    test_images = payload["test_images"].float() / 255.0  # 同样处理测试集
    train_labels = payload["train_labels"]  # 训练标签，LongTensor
    test_labels = payload["test_labels"]  # 测试标签

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 按 (C,H,W) 求均值，keepdim 保持 (1,3,1,1) 方便广播
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 逐通道标准差；加 epsilon 防止除零
    train_images = (train_images - mean) / std  # 标准化训练图像
    test_images = (test_images - mean) / std  # 用训练集的 mean/std 标准化测试图像，避免信息泄漏

    train_loader = DataLoader(  # 构建训练数据加载器
        TensorDataset(train_images, train_labels),  # 把图像和标签配对成一个 Dataset
        batch_size=64,  # 每批 64 张
        shuffle=True,  # 每个 epoch 打乱顺序
        num_workers=0,  # Windows 下先用单进程，减少进程启动开销
    )  # 结束 DataLoader
    test_loader = DataLoader(  # 测试加载器
        TensorDataset(test_images, test_labels),  # 测试集 Dataset
        batch_size=128,  # 评估时 batch 可以大一些
        shuffle=False,  # 评估不需要打乱
    )  # 结束 DataLoader

    model = MiniResNet(num_classes=10, base_channels=32).to(device)  # 实例化小 ResNet 并移动到 GPU
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # AdamW；weight_decay 是解耦权重衰减
    epochs = 15  # 小数据上训练 15 个 epoch 做可行性验证
    param_count = sum(p.numel() for p in model.parameters())  # 统计参数数量

    print(f"device={device} train={tuple(train_images.shape)} test={tuple(test_images.shape)}")  # 打印数据形状
    print(f"params={param_count:,} mean={mean.flatten().tolist()} std={std.flatten().tolist()}")  # 打印模型规模和标准化统计
    x, y = next(iter(train_loader))  # 取第一个 batch 检查形状
    print(f"batch x={tuple(x.shape)} y={tuple(y.shape)}")  # 应为 (64,3,32,32) 和 (64,)

    started = time.perf_counter()  # 记录开始时间
    for epoch in range(1, epochs + 1):  # 逐 epoch 训练
        model.train()  # 切到训练模式；Dropout/BatchNorm 会更新
        running_loss = 0.0  # 累计该 epoch 的 loss
        seen = 0  # 累计样本数
        for images, labels in train_loader:  # 逐 batch 迭代
            images = images.to(device)  # 数据上 GPU
            labels = labels.to(device)  # 标签上 GPU
            logits = model(images)  # 前向传播
            loss = F.cross_entropy(logits, labels)  # 交叉熵，内部做 log_softmax + NLL
            optimizer.zero_grad(set_to_none=True)  # 清除旧梯度
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
            running_loss += loss.item() * labels.size(0)  # 记录该 batch 的加权 loss
            seen += labels.size(0)  # 记录样本数
        train_loss = running_loss / seen  # 该 epoch 的训练平均 loss
        test_loss, test_acc = evaluate(model, test_loader, device)  # 每个 epoch 结束后测一次
        print(f"epoch={epoch:02d} train_loss={train_loss:.4f} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")  # 输出三组指标

    test_loss, test_acc = evaluate(model, test_loader, device)  # 最终再评估一次，保证最后一行是最终参数
    elapsed = time.perf_counter() - started  # 计算总耗时
    print(f"final test_loss={test_loss:.4f} test_acc={test_acc:.4f} elapsed={elapsed:.2f}s")  # 最终摘要


if __name__ == "__main__":  # 只有直接运行才执行
    main()  # 启动实验
