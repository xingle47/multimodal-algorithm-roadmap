"""Train the online-RL stage of a CascadeRL-style toy VLM.

Run from the repository root:
    .venv\\Scripts\\python courses\\19-internvl-3.5\\impl\\run.py
"""

from __future__ import annotations  # 延迟类型注解求值
import copy  # 复制参考模型
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵与 KL
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import PolicyNet, grpo_loss  # 本目录模型和 RL 损失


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

    model = PolicyNet(num_classes=10, d_model=64).to(device)  # 策略网络
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 阶段 1 优化器
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,}")  # 模型信息

    print("stage=1 supervised warmup")  # 阶段 1 标题
    for epoch in range(1, 7):  # 监督初始化 6 轮
        model.train()  # 训练模式
        for images, labels in train_loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            logits = model(images)  # 前向
            loss = F.cross_entropy(logits, labels)  # 监督损失
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            optimizer.step()  # 更新
        test_loss, test_acc = evaluate(model, test_loader, device)  # 测试
        print(f"epoch={epoch:02d} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")  # 输出

    before_loss, before_acc = evaluate(model, test_loader, device)  # 阶段 1 结束准确率
    print(f"before_rl test_loss={before_loss:.4f} test_acc={before_acc:.4f}")  # 记录

    reference = copy.deepcopy(model)  # 冻结参考模型，作为 KL 锚点
    reference.eval()  # 参考模型评估模式
    for param in reference.parameters():  # 参考模型不需要梯度
        param.requires_grad = False  # 冻结
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)  # 阶段 2 RL 优化器
    steps = 150  # 在线 RL 步数
    started = time.perf_counter()  # 计时
    print("stage=2 online RL")  # 阶段 2 标题

    for step in range(1, steps + 1):  # 在线 RL 循环
        model.train()  # 训练模式
        chosen = torch.randint(0, train_images.size(0), (32,))  # 随机采样图像
        images = train_images[chosen].to(device)  # (B,3,32,32)
        labels = train_labels[chosen].to(device)  # (B,)
        logits = model(images)  # 策略 logits
        rl_loss, mean_reward = grpo_loss(logits, labels, group_size=4, entropy_coef=0.01)  # 组归一化策略梯度
        with torch.no_grad():  # 参考模型前向不记录梯度
            ref_logits = reference(images)  # 参考模型输出
        kl = F.kl_div(  # 与参考模型保持接近
            F.log_softmax(logits, dim=-1),  # 策略 log 概率
            F.softmax(ref_logits, dim=-1),  # 参考概率
            reduction="batchmean",  # 按样本平均
        )  # 结束 KL
        loss = rl_loss + 0.1 * kl  # RL 目标 + KL 正则
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向
        optimizer.step()  # 更新
        if step % 25 == 0:  # 周期性评估
            test_loss, test_acc = evaluate(model, test_loader, device)  # 测试
            print(f"step={step:03d} reward={mean_reward.item():.4f} kl={kl.item():.4f} test_acc={test_acc:.4f}")  # 输出

    test_loss, test_acc = evaluate(model, test_loader, device)  # 最终评估
    elapsed = time.perf_counter() - started  # 耗时
    print(f"after_rl test_loss={test_loss:.4f} test_acc={test_acc:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
