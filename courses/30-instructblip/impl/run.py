"""Train the tiny instruction-aware Q-Former on two switchable tasks."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵

from core import MiniInstructBLIP  # 本目录模型


def make_prompt_pair(p0: str, p1: str, device: torch.device):  # 两个指令共用字符词表
    chars = sorted(set(p0 + p1))  # 词表
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 留给 padding
    max_len = max(len(p0), len(p1))  # 最长长度
    p0_ids = torch.zeros((1, max_len), dtype=torch.long)  # p0 ids
    p0_mask = torch.zeros((1, max_len), dtype=torch.float32)  # p0 mask
    p1_ids = torch.zeros((1, max_len), dtype=torch.long)  # p1 ids
    p1_mask = torch.zeros((1, max_len), dtype=torch.float32)  # p1 mask
    p0_ids[0, : len(p0)] = torch.tensor([stoi[ch] for ch in p0])  # p0 字符 id
    p0_mask[0, : len(p0)] = 1.0  # p0 有效位
    p1_ids[0, : len(p1)] = torch.tensor([stoi[ch] for ch in p1])  # p1 字符 id
    p1_mask[0, : len(p1)] = 1.0  # p1 有效位
    return p0_ids.to(device), p0_mask.to(device), p1_ids.to(device), p1_mask.to(device), len(chars) + 1  # 返回


def evaluate(model: torch.nn.Module, images: torch.Tensor, labels: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor, task: int, device: torch.device) -> float:  # 评测一个任务
    model.eval()  # 评估模式
    correct = 0  # 正确数
    total = 0  # 总数
    with torch.no_grad():  # 关闭梯度
        for start in range(0, images.size(0), 128):  # 分批
            batch = images[start : start + 128].to(device)  # 图像
            target = labels[start : start + 128].to(device)  # 标签
            class_logits, binary_logits = model(batch, ids.expand(batch.size(0), -1), mask.expand(batch.size(0), -1))  # 前向
            logits = class_logits if task == 0 else binary_logits  # 选任务头
            correct += (logits.argmax(dim=1) == target).sum().item()  # 命中
            total += target.size(0)  # 样本数
    return correct / total  # 准确率


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 数据
    if not data_path.exists():  # 检查
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 提示
    payload = torch.load(data_path, weights_only=True)  # 读取
    train_images = payload["train_images"].float() / 255.0  # 图像
    test_images = payload["test_images"].float() / 255.0  # 测试
    train_labels = payload["train_labels"]  # 10 类标签
    test_labels = payload["test_labels"]  # 测试标签
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train_images = (train_images - mean) / std  # 标准化
    test_images = (test_images - mean) / std  # 标准化
    animal_ids = torch.tensor([2, 3, 4, 5, 6, 7])  # CIFAR 中 bird/cat/deer/dog/frog/horse
    train_binary = torch.isin(train_labels, animal_ids).long()  # 0/1 标签
    test_binary = torch.isin(test_labels, animal_ids).long()  # 测试二分类标签

    p0 = "what is the exact class?"  # 任务 0 指令
    p1 = "is this an animal or a vehicle?"  # 任务 1 指令
    p0_ids, p0_mask, p1_ids, p1_mask, vocab_size = make_prompt_pair(p0, p1, device)  # 编码两个指令
    model = MiniInstructBLIP(vocab_size=vocab_size, d_model=64, n_heads=4, num_queries=8, num_layers=2).to(device)  # 构建模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,} tasks=class10,animal_vehicle queries=8")  # 模型信息

    steps = 600  # 训练步数
    started = time.perf_counter()  # 计时
    for step in range(1, steps + 1):  # 交替训练两个任务
        model.train()  # 训练模式
        chosen = torch.randint(0, train_images.size(0), (64,))  # 随机图像
        images = train_images[chosen].to(device)  # (64,3,32,32)
        labels10 = train_labels[chosen].to(device)  # 10 类标签
        labels2 = train_binary[chosen].to(device)  # 二分类标签
        task = step % 2  # 交替选择任务
        ids = p0_ids if task == 0 else p1_ids  # 选择指令
        mask = p0_mask if task == 0 else p1_mask  # 对应 mask
        class_logits, binary_logits = model(images, ids.expand(64, -1), mask.expand(64, -1))  # 前向
        if task == 0:  # 10 类任务
            loss = F.cross_entropy(class_logits, labels10)  # 10 类交叉熵
        else:  # 动物/车辆任务
            loss = F.cross_entropy(binary_logits, labels2)  # 二分类交叉熵
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向
        optimizer.step()  # 更新
        if step % 100 == 0:  # 打印
            print(f"step={step:03d} task={task} loss={loss.item():.4f}")  # 当前损失

    elapsed = time.perf_counter() - started  # 耗时
    acc_class = evaluate(model, test_images, test_labels, p0_ids, p0_mask, 0, device)  # 任务 0
    acc_binary = evaluate(model, test_images, test_binary, p1_ids, p1_mask, 1, device)  # 任务 1
    with torch.no_grad():  # query 差异检查
        sample = test_images[:64].to(device)  # 同一批图像
        q0 = model.encode_queries(sample, p0_ids.expand(64, -1), p0_mask.expand(64, -1))  # 用指令 0
        q1 = model.encode_queries(sample, p1_ids.expand(64, -1), p1_mask.expand(64, -1))  # 用指令 1
        query_diff = (q0 - q1).abs().mean().item()  # query 差异
    print(f"final acc10={acc_class:.4f} acc_binary={acc_binary:.4f} query_diff={query_diff:.6f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
