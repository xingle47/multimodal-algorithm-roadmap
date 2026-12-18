"""Train the survey's early-fusion toy VLM on CIFAR-10.

Run from the repository root:
    .venv\\Scripts\\python courses\\10-vlm-survey\\impl\\run.py
"""

from pathlib import Path  # 定位仓库根目录
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import EarlyFusionVLM  # 本目录的早期融合模型


def make_prompt(prompt: str, max_len: int, device: torch.device):  # 字符级 prompt → ids + mask
    chars = sorted(set(prompt))  # 词表由 prompt 里的字符组成
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 留给 padding
    ids = torch.zeros((1, max_len), dtype=torch.long)  # 固定长度
    mask = torch.zeros((1, max_len), dtype=torch.float32)  # 有效位置
    token_ids = [stoi[ch] for ch in prompt]  # 编码
    ids[0, : len(token_ids)] = torch.tensor(token_ids)  # 填入左侧
    mask[0, : len(token_ids)] = 1.0  # 标记有效
    return ids.to(device), mask.to(device), len(chars) + 1  # ids、mask、词表大小


def evaluate(model: torch.nn.Module, loader: DataLoader, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor, device: torch.device):  # 评估
    model.eval()  # 评估模式
    total_loss = 0.0  # 总 loss
    correct = 0  # 正确数
    total = 0  # 样本数
    with torch.no_grad():  # 不记录梯度
        for images, labels in loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            B = images.size(0)  # batch 大小
            text_ids = prompt_ids.expand(B, -1)  # 每张图配同一段文本 prompt
            text_mask = prompt_mask.expand(B, -1)  # mask 同步
            logits = model(images, text_ids, text_mask)  # 前向
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()  # 当前 batch 总 loss
            correct += (logits.argmax(dim=1) == labels).sum().item()  # 正确数
            total += B  # 累计样本
    return total_loss / total, correct / total  # 返回平均 loss、accuracy


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 数据
    if not data_path.exists():  # 检查
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 缺失提示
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

    prompt = "what is in this image?"  # 所有图像共用同一个问题，测试早期融合接口
    prompt_ids, prompt_mask, vocab_size = make_prompt(prompt, 32, device)  # 文本侧 token
    model = EarlyFusionVLM(vocab_size=vocab_size, d_model=64, n_heads=4, num_classes=10).to(device)  # 构建模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    epochs = 15  # 训练轮数
    params = sum(p.numel() for p in model.parameters())  # 参数量

    print(f"device={device} train={tuple(train_images.shape)} test={tuple(test_images.shape)}")  # 数据形状
    print(f"params={params:,} vocab_size={vocab_size} prompt={prompt!r}")  # 模型信息
    x, y = next(iter(train_loader))  # 检查 batch
    print(f"batch x={tuple(x.shape)} y={tuple(y.shape)}")  # 打印形状

    started = time.perf_counter()  # 计时
    for epoch in range(1, epochs + 1):  # 逐 epoch
        model.train()  # 训练模式
        running_loss = 0.0  # epoch loss
        seen = 0  # 样本数
        for images, labels in train_loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            B = images.size(0)  # batch 大小
            text_ids = prompt_ids.expand(B, -1)  # 文本 ids 重复
            text_mask = prompt_mask.expand(B, -1)  # mask 重复
            logits = model(images, text_ids, text_mask)  # 前向
            loss = F.cross_entropy(logits, labels)  # 交叉熵
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向传播
            optimizer.step()  # 更新
            running_loss += loss.item() * labels.size(0)  # 累加
            seen += labels.size(0)  # 累计
        train_loss = running_loss / seen  # 平均训练 loss
        test_loss, test_acc = evaluate(model, test_loader, prompt_ids, prompt_mask, device)  # 测试
        print(f"epoch={epoch:02d} train_loss={train_loss:.4f} test_loss={test_loss:.4f} test_acc={test_acc:.4f}")  # 输出

    test_loss, test_acc = evaluate(model, test_loader, prompt_ids, prompt_mask, device)  # 最终评估
    elapsed = time.perf_counter() - started  # 耗时
    print(f"final test_loss={test_loss:.4f} test_acc={test_acc:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
