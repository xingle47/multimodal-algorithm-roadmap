"""Train a tiny GLM-4.1V RLCS (curriculum sampling) policy on CIFAR-10."""

from __future__ import annotations  # 延迟类型注解求值
import copy  # 复制参考模型
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵与 KL

from core import PolicyNet, grpo_loss  # 本目录核心


def evaluate(model: torch.nn.Module, images: torch.Tensor, labels: torch.Tensor, device: torch.device):  # 测试集准确率
    model.eval()  # 评估模式
    correct = 0  # 正确数
    total = 0  # 总数
    with torch.no_grad():  # 关闭梯度
        for start in range(0, images.size(0), 128):  # 分批
            batch_images = images[start : start + 128].to(device)  # 当前批
            batch_labels = labels[start : start + 128].to(device)  # 当前标签
            logits = model(batch_images)  # 前向
            correct += (logits.argmax(dim=1) == batch_labels).sum().item()  # 命中数
            total += batch_labels.size(0)  # 样本数
    return correct / total  # 准确率


def class_mean_loss(model: torch.nn.Module, images: torch.Tensor, labels: torch.Tensor, device: torch.device, num_classes: int = 10) -> torch.Tensor:  # 每类平均 loss，作为难度估计
    model.eval()  # 评估模式
    losses = torch.zeros(num_classes, device=device)  # 每类 loss 总和
    counts = torch.zeros(num_classes, device=device)  # 每类样本数
    with torch.no_grad():  # 关闭梯度
        for start in range(0, images.size(0), 256):  # 分批
            batch_images = images[start : start + 256].to(device)  # 图像
            batch_labels = labels[start : start + 256].to(device)  # 标签
            per_sample = F.cross_entropy(model(batch_images), batch_labels, reduction="none")  # 每样本 loss
            losses.scatter_add_(0, batch_labels, per_sample)  # 按类别累加
            counts.scatter_add_(0, batch_labels, torch.ones_like(per_sample))  # 按类别计数
    return losses / counts.clamp(min=1.0)  # 平均 loss


def sample_active(images: torch.Tensor, labels: torch.Tensor, active_classes: list[int], batch_size: int, device: torch.device):  # 只从当前课程类别采样
    mask = torch.isin(labels, torch.tensor(active_classes, dtype=labels.dtype))  # 标记属于当前阶段的样本
    indices = torch.nonzero(mask, as_tuple=False).squeeze(1)  # 可用下标
    picked = indices[torch.randint(0, indices.numel(), (batch_size,))]  # 有放回抽样
    return images[picked].to(device), labels[picked].to(device)  # 返回 batch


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
    classes = payload["classes"]  # 类名
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train_images = (train_images - mean) / std  # 标准化
    test_images = (test_images - mean) / std  # 标准化

    model = PolicyNet(num_classes=10, d_model=64).to(device)  # 策略网络
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 监督优化器
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,}")  # 模型信息

    print("stage=1 supervised warmup")  # 阶段 1 标题
    for epoch in range(1, 6):  # 监督 warmup 5 轮
        model.train()  # 训练模式
        for start in range(0, train_images.size(0), 64):  # 手动分批
            images = train_images[start : start + 64].to(device)  # 当前批
            labels = train_labels[start : start + 64].to(device)  # 当前标签
            logits = model(images)  # 前向
            loss = F.cross_entropy(logits, labels)  # 监督损失
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            optimizer.step()  # 更新
        acc = evaluate(model, test_images, test_labels, device)  # 测试
        print(f"epoch={epoch} test_acc={acc:.4f}")  # 输出

    difficulty = class_mean_loss(model, train_images, train_labels, device)  # 每类平均 loss
    order = torch.argsort(difficulty).tolist()  # 从最容易到最难的类别顺序
    print("class_order=" + ",".join(classes[i] for i in order))  # 打印课程类别顺序
    print("class_loss=" + ",".join(f"{difficulty[i].item():.3f}" for i in order))  # 打印难度

    reference = copy.deepcopy(model)  # 冻结参考模型
    reference.eval()  # 评估模式
    for param in reference.parameters():  # 关闭参考模型梯度
        param.requires_grad = False  # 冻结
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.0)  # RL 优化器
    started = time.perf_counter()  # 计时
    print("stage=2 RLCS online RL")  # 阶段 2 标题

    for stage, active_count in enumerate((4, 6, 8, 10), start=1):  # 课程阶段：逐渐加入更难类别
        active_classes = order[:active_count]  # 当前阶段允许的类别
        print(f"curriculum_stage={stage} active_classes={active_classes}")  # 打印当前课程
        for step in range(1, 51):  # 每阶段 50 步
            model.train()  # 训练模式
            images, labels = sample_active(train_images, train_labels, active_classes, 32, device)  # 当前课程 batch
            logits = model(images)  # 策略 logits
            rl_loss, mean_reward = grpo_loss(logits, labels, group_size=4, entropy_coef=0.01)  # 组归一化策略梯度
            with torch.no_grad():  # 参考模型不记录梯度
                ref_logits = reference(images)  # 参考输出
            kl = F.kl_div(F.log_softmax(logits, dim=-1), F.softmax(ref_logits, dim=-1), reduction="batchmean")  # KL
            loss = rl_loss + 0.1 * kl  # 总损失
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            optimizer.step()  # 更新
        acc = evaluate(model, test_images, test_labels, device)  # 当前阶段测试
        print(f"curriculum_stage={stage} reward={mean_reward.item():.4f} test_acc={acc:.4f}")  # 输出

    acc = evaluate(model, test_images, test_labels, device)  # 最终准确率
    elapsed = time.perf_counter() - started  # 耗时
    print(f"final test_acc={acc:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
