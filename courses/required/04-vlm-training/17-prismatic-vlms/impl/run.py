"""Run a Prismatic-style fixed-budget ablation on CIFAR-10."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniVLM  # 本目录模型


def make_prompt(prompt: str, max_len: int, device: torch.device):  # 字符 prompt -> ids/mask/vocab
    chars = sorted(set(prompt))  # 词表
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 留给 padding
    ids = torch.zeros((1, max_len), dtype=torch.long)  # 固定长度
    mask = torch.zeros((1, max_len), dtype=torch.float32)  # 有效位
    token_ids = [stoi[ch] for ch in prompt]  # 字符 id
    ids[0, : len(token_ids)] = torch.tensor(token_ids)  # 填入
    mask[0, : len(token_ids)] = 1.0  # 有效标记
    return ids.to(device), mask.to(device), len(chars) + 1  # 返回


def evaluate(model: torch.nn.Module, loader: DataLoader, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor, device: torch.device):  # 评测
    model.eval()  # 评估模式
    total_loss = 0.0  # 总 loss
    correct = 0  # 正确数
    total = 0  # 样本数
    with torch.no_grad():  # 关闭梯度
        for images, labels in loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            logits = model(images, prompt_ids.expand(images.size(0), -1), prompt_mask.expand(images.size(0), -1))  # 前向
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()  # 当前 batch loss
            correct += (logits.argmax(dim=1) == labels).sum().item()  # 命中
            total += labels.size(0)  # 样本数
    return total_loss / total, correct / total  # 平均 loss、accuracy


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

    prompt = "what is in this image?"  # 固定 prompt
    prompt_ids, prompt_mask, vocab_size = make_prompt(prompt, 32, device)  # token 化
    print(f"device={device} prompt_vocab={vocab_size}")  # 设备

    results = []  # 汇总
    for projector_type in ("linear", "mlp"):  # 两种 projector
        for visual_tokens in (4, 16, 64):  # 三种视觉 token 预算
            torch.manual_seed(1337)  # 每个配置固定种子
            model = MiniVLM(  # 构建可配置 VLM
                vocab_size=vocab_size,  # 文本词表
                projector_type=projector_type,  # linear 或 mlp
                visual_tokens=visual_tokens,  # 视觉 token 数
                d_vision=128,  # 视觉宽度
                d_model=64,  # 语言骨干宽度
            ).to(device)  # 上设备
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
            params = sum(p.numel() for p in model.parameters())  # 参数量
            started = time.perf_counter()  # 计时
            for epoch in range(1, 6):  # 固定 5 个 epoch
                model.train()  # 训练模式
                for images, labels in train_loader:  # 遍历 batch
                    images = images.to(device)  # 上设备
                    labels = labels.to(device)  # 上设备
                    logits = model(images, prompt_ids.expand(images.size(0), -1), prompt_mask.expand(images.size(0), -1))  # 前向
                    loss = F.cross_entropy(logits, labels)  # 交叉熵
                    optimizer.zero_grad(set_to_none=True)  # 清空梯度
                    loss.backward()  # 反向
                    optimizer.step()  # 更新
                test_loss, test_acc = evaluate(model, test_loader, prompt_ids, prompt_mask, device)  # 测试
                print(f"projector={projector_type} tokens={visual_tokens} epoch={epoch:02d} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")  # 输出
            elapsed = time.perf_counter() - started  # 耗时
            results.append((projector_type, visual_tokens, params, test_acc, test_loss, elapsed))  # 汇总
            print(f"RESULT projector={projector_type} tokens={visual_tokens} params={params:,} test_acc={test_acc:.4f} elapsed={elapsed:.2f}s")  # 结果行

    print("summary:")  # 汇总标题
    for projector_type, visual_tokens, params, test_acc, test_loss, elapsed in results:  # 打印
        print(f"projector={projector_type} tokens={visual_tokens} params={params:,} test_acc={test_acc:.4f} test_loss={test_loss:.4f} elapsed={elapsed:.2f}s")  # 汇总行


if __name__ == "__main__":  # 直接执行
    main()  # 开始
