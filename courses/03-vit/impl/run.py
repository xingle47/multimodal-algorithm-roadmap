"""Train MiniViT on the tiny CIFAR-10 subset.

Run from the repository root:
    .venv\\Scripts\\python courses\\03-vit\\impl\\run.py
"""

from pathlib import Path  # 定位仓库根目录
import time  # 统计运行时间
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵等函数式接口
from torch.utils.data import DataLoader, TensorDataset  # 批处理工具

from core import MiniViT  # 导入本目录的 ViT 实现


def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device):  # 在验证集上计算平均 loss 与准确率
    model.eval()  # 评估模式
    loss_sum = 0.0  # 总 loss
    correct = 0  # 正确预测数
    total = 0  # 总样本数
    with torch.no_grad():  # 关闭梯度
        for images, labels in loader:  # 遍历 batch
            images = images.to(device)  # 图像上设备
            labels = labels.to(device)  # 标签上设备
            logits = model(images)  # 前向传播
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()  # 当前 batch 的总交叉熵
            correct += (logits.argmax(dim=1) == labels).sum().item()  # argmax 得到预测类别
            total += labels.size(0)  # 累加 batch 大小
    return loss_sum / total, correct / total  # 返回平均 loss、准确率


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 选择 GPU/CPU
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 小 CIFAR 数据
    if not data_path.exists():  # 检查数据
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 提示准备数据

    payload = torch.load(data_path, weights_only=True)  # 读取子集
    train_images = payload["train_images"].float() / 255.0  # 转成 [0,1] 浮点
    test_images = payload["test_images"].float() / 255.0  # 测试集同理
    train_labels = payload["train_labels"]  # 训练标签
    test_labels = payload["test_labels"]  # 测试标签

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 训练集逐通道均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 训练集逐通道标准差
    train_images = (train_images - mean) / std  # 标准化训练图像
    test_images = (test_images - mean) / std  # 用训练统计量标准化测试图像

    train_loader = DataLoader(  # 训练加载器
        TensorDataset(train_images, train_labels),  # 图像-标签对
        batch_size=64,  # 批大小
        shuffle=True,  # 打乱
        num_workers=0,  # Windows 单进程
    )  # 结束训练加载器
    test_loader = DataLoader(  # 测试加载器
        TensorDataset(test_images, test_labels),  # 测试数据
        batch_size=128,  # 大批量评估
        shuffle=False,  # 不打乱
    )  # 结束测试加载器

    model = MiniViT(  # 创建小 ViT
        image_size=32,  # CIFAR 图像是 32x32
        patch_size=4,  # 每个 patch 4x4，共 64 个 image token
        in_channels=3,  # RGB
        d_model=64,  # 每个 token 64 维
        n_heads=4,  # 4 头，每头 16 维
        n_layers=2,  # 2 个 block；小数据上控制规模
        mlp_ratio=2.0,  # FFN 内部 128 维
        dropout=0.1,  # 稍微加 dropout 抑制过拟合
        num_classes=10,  # 10 个 CIFAR 类别
    ).to(device)  # 移到 GPU
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # AdamW 优化器
    epochs = 15  # 可行性验证的 epoch 数
    param_count = sum(p.numel() for p in model.parameters())  # 统计参数量

    print(f"device={device} train={tuple(train_images.shape)} test={tuple(test_images.shape)}")  # 打印数据形状
    print(f"params={param_count:,} patches={model.patch_embed.num_patches}")  # 打印参数量和 patch 数
    x, y = next(iter(train_loader))  # 取一个 batch
    print(f"batch x={tuple(x.shape)} y={tuple(y.shape)}")  # 验证输入形状

    started = time.perf_counter()  # 计时开始
    for epoch in range(1, epochs + 1):  # 训练多个 epoch
        model.train()  # 训练模式
        running_loss = 0.0  # 本 epoch loss
        seen = 0  # 本 epoch 样本数
        for images, labels in train_loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            logits = model(images)  # 前向
            loss = F.cross_entropy(logits, labels)  # 交叉熵
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向传播
            optimizer.step()  # 更新
            running_loss += loss.item() * labels.size(0)  # 累加 loss
            seen += labels.size(0)  # 累加样本数
        train_loss = running_loss / seen  # 平均训练 loss
        test_loss, test_acc = evaluate(model, test_loader, device)  # 测试集评估
        print(f"epoch={epoch:02d} train_loss={train_loss:.4f} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")  # 打印指标

    test_loss, test_acc = evaluate(model, test_loader, device)  # 最终评估
    elapsed = time.perf_counter() - started  # 总耗时
    print(f"final test_loss={test_loss:.4f} test_acc={test_acc:.4f} elapsed={elapsed:.2f}s")  # 最终摘要


if __name__ == "__main__":  # 直接执行
    main()  # 开始训练
