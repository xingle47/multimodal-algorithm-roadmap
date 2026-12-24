"""Train the tiny Flamingo resampler + gated cross-attention model."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniFlamingo  # 本目录模型


def make_prompt(prompt: str, max_len: int, device: torch.device):  # 字符级 prompt
    chars = sorted(set(prompt))  # 词表
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 留给 padding
    ids = torch.zeros((1, max_len), dtype=torch.long)  # 固定长度
    mask = torch.zeros((1, max_len), dtype=torch.float32)  # 有效位
    token_ids = [stoi[ch] for ch in prompt]  # 字符 id
    ids[0, : len(token_ids)] = torch.tensor(token_ids)  # 填入
    mask[0, : len(token_ids)] = 1.0  # 标记有效
    return ids.to(device), mask.to(device), len(chars) + 1  # 返回


def evaluate(model: torch.nn.Module, loader: DataLoader, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor, device: torch.device):  # 测试
    model.eval()  # 评估模式
    total_loss = 0.0  # 总 loss
    correct = 0  # 正确数
    total = 0  # 样本数
    with torch.no_grad():  # 关闭梯度
        for images, labels in loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            ids = prompt_ids.expand(images.size(0), -1)  # 文本重复
            mask = prompt_mask.expand(images.size(0), -1)  # mask 重复
            logits = model(images, ids, mask)  # 前向
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()  # 当前 batch loss
            correct += (logits.argmax(dim=1) == labels).sum().item()  # 命中
            total += labels.size(0)  # 样本数
    return total_loss / total, correct / total  # 平均 loss、accuracy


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
    train_loader = DataLoader(TensorDataset(train_images, train_labels), batch_size=64, shuffle=True, num_workers=0)  # 训练
    test_loader = DataLoader(TensorDataset(test_images, test_labels), batch_size=128, shuffle=False, num_workers=0)  # 测试

    prompt = "what is in this image?"  # 固定 prompt
    prompt_ids, prompt_mask, vocab_size = make_prompt(prompt, 32, device)  # token 化
    model = MiniFlamingo(vocab_size=vocab_size, num_classes=10, d_model=64).to(device)  # 构建 Flamingo toy
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,} visual_tokens=16 queries=4 gate_init=0")  # 模型信息

    images, labels = next(iter(train_loader))  # 取一个 batch 做梯度检查
    images = images.to(device)  # 上设备
    labels = labels.to(device)  # 上设备
    ids = prompt_ids.expand(images.size(0), -1)  # prompt 重复
    mask = prompt_mask.expand(images.size(0), -1)  # mask 重复
    logits = model(images, ids, mask)  # 前向
    loss = F.cross_entropy(logits, labels)  # 损失
    loss.backward()  # 反向
    gate_grad = model.cross_attn.gate.grad is not None  # gate 是否拿到梯度
    print(f"gradient_check logits_shape={tuple(logits.shape)} gate_grad={gate_grad}")  # 输出 shape/梯度检查
    optimizer.zero_grad(set_to_none=True)  # 清空检查梯度

    started = time.perf_counter()  # 计时
    for epoch in range(1, 13):  # 12 个 epoch
        model.train()  # 训练模式
        for images, labels in train_loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            ids = prompt_ids.expand(images.size(0), -1)  # prompt
            mask = prompt_mask.expand(images.size(0), -1)  # mask
            logits = model(images, ids, mask)  # 前向
            loss = F.cross_entropy(logits, labels)  # 交叉熵
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            optimizer.step()  # 更新
        test_loss, test_acc = evaluate(model, test_loader, prompt_ids, prompt_mask, device)  # 测试
        gate_abs = model.cross_attn.gate.detach().abs().mean().item()  # gate 绝对值均值
        print(f"epoch={epoch:02d} test_loss={test_loss:.4f} test_acc={test_acc:.4f} gate_abs={gate_abs:.4f}")  # 输出

    test_loss, test_acc = evaluate(model, test_loader, prompt_ids, prompt_mask, device)  # 最终
    elapsed = time.perf_counter() - started  # 耗时
    gate_abs = model.cross_attn.gate.detach().abs().mean().item()  # 最终 gate
    print(f"final test_loss={test_loss:.4f} test_acc={test_acc:.4f} gate_abs={gate_abs:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
