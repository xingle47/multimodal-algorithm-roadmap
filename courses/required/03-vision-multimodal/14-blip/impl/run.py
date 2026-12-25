"""Train the tiny BLIP ITM branch on CIFAR-10 class prompts.

Run from the repository root:
    .venv\\Scripts\\python courses\\06-blip\\impl\\run.py
"""

from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 二元交叉熵
from core import MiniBLIP  # 本目录核心模块


def make_text_batch(prompts: list[str], device: torch.device):  # 构造字符级 prompt 的 ids 与 mask
    chars = sorted(set("".join(prompts)))  # 所有出现过的字符
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 留给 padding
    max_len = max(len(prompt) for prompt in prompts)  # 最长 prompt
    ids = torch.zeros((len(prompts), max_len), dtype=torch.long)  # 全零初始化
    mask = torch.zeros((len(prompts), max_len), dtype=torch.float32)  # 有效位置标 1
    for row, prompt in enumerate(prompts):  # 逐条编码
        token_ids = [stoi[ch] for ch in prompt]  # 字符转 id
        ids[row, : len(token_ids)] = torch.tensor(token_ids)  # 填入开头
        mask[row, : len(token_ids)] = 1.0  # 标记有效
    return ids.to(device), mask.to(device), len(chars) + 1  # 返回文本张量和词表大小


def ranking_accuracy(model: MiniBLIP, images: torch.Tensor, labels: torch.Tensor, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor, device: torch.device) -> float:  # 用 ITM 做 10 类匹配
    model.eval()  # 评估模式
    num_classes = prompt_ids.size(0)  # 10 个类别的文本 prompt
    correct = 0  # 正确数
    total = 0  # 总数
    with torch.no_grad():  # 不记录梯度
        for start in range(0, images.size(0), 64):  # 每次处理 64 张图
            batch = images[start : start + 64].to(device)  # (B,3,32,32)
            labels_batch = labels[start : start + 64].to(device)  # (B,)
            B = batch.size(0)  # 当前 batch 大小
            repeated = batch.repeat_interleave(num_classes, dim=0)  # 每张图复制 10 次，配 10 个文本
            text_ids = prompt_ids.repeat(B, 1)  # 10 条 prompt 重复 B 次
            text_mask = prompt_mask.repeat(B, 1)  # mask 同步重复
            logits = model(repeated, text_ids, text_mask).view(B, num_classes)  # (B,10) 的匹配分数矩阵
            predictions = logits.argmax(dim=1)  # 取分数最高的类别
            correct += (predictions == labels_batch).sum().item()  # 累计命中
            total += B  # 累计样本
    return correct / total  # 排名准确率


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定种子
    if torch.cuda.is_available():  # GPU 上也会随机
        torch.cuda.manual_seed_all(1337)  # 固定 GPU 采样
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 选择设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 本地 CIFAR 子集
    if not data_path.exists():  # 数据检查
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 缺失提示
    payload = torch.load(data_path, weights_only=True)  # 读取数据
    train_images = payload["train_images"].float() / 255.0  # 转浮点
    test_images = payload["test_images"].float() / 255.0  # 测试
    train_labels = payload["train_labels"]  # 训练标签
    test_labels = payload["test_labels"]  # 测试标签
    classes = payload["classes"]  # 10 个类名
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train_images = (train_images - mean) / std  # 标准化训练
    test_images = (test_images - mean) / std  # 标准化测试

    prompts = [f"a photo of a {name}" for name in classes]  # 文本端 prompt
    prompt_ids, prompt_mask, vocab_size = make_text_batch(prompts, device)  # token 化
    model = MiniBLIP(vocab_size=vocab_size, d_model=64, n_heads=4, max_len=32).to(device)  # 构建模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    batch_size = 32  # 每步图像 batch
    steps = 400  # 训练步数
    param_count = sum(p.numel() for p in model.parameters())  # 参数量

    print(f"device={device} train={tuple(train_images.shape)} test={tuple(test_images.shape)}")  # 数据形状
    print(f"params={param_count:,} vocab_size={vocab_size}")  # 模型规模
    initial_acc = ranking_accuracy(model, test_images, test_labels, prompt_ids, prompt_mask, device)  # 训练前基线与匹配能力
    print(f"step=0000 ranking_acc={initial_acc:.4f}")  # 初始 10 类匹配

    started = time.perf_counter()  # 计时
    for step in range(1, steps + 1):  # 训练循环
        model.train()  # 训练模式
        chosen = torch.randint(0, train_images.size(0), (batch_size,))  # 随机选 batch 张图
        images = train_images[chosen].to(device)  # (B,3,32,32)
        labels = train_labels[chosen].to(device)  # (B,) 真实类
        offsets = torch.randint(1, len(classes), (batch_size,), device=device)  # 1..9 的偏移，保证负类不同
        negative_labels = (labels + offsets) % len(classes)  # 循环取另一个类别作为负样本
        positives = prompt_ids[labels]  # (B,L) 正确文本
        positives_mask = prompt_mask[labels]  # (B,L)
        negatives = prompt_ids[negative_labels]  # (B,L) 错误文本
        negatives_mask = prompt_mask[negative_labels]  # (B,L)

        pair_images = torch.cat([images, images], dim=0)  # 正负对共用同一张图
        pair_ids = torch.cat([positives, negatives], dim=0)  # 正文本 + 负文本
        pair_mask = torch.cat([positives_mask, negatives_mask], dim=0)  # 对应 mask
        pair_targets = torch.cat(  # 正样本标 1，负样本标 0
            [torch.ones(batch_size, device=device), torch.zeros(batch_size, device=device)]  # 前 B 个是正样本，后 B 个是负样本
        )  # 结束 targets
        logits = model(pair_images, pair_ids, pair_mask)  # (2B,) 匹配分数
        loss = F.binary_cross_entropy_with_logits(logits, pair_targets)  # 图文匹配二分类
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新

        if step % 50 == 0:  # 周期性评估
            acc = ranking_accuracy(model, test_images, test_labels, prompt_ids, prompt_mask, device)  # 10 类匹配准确率
            print(f"step={step:04d} loss={loss.item():.4f} ranking_acc={acc:.4f}")  # 打印指标

    final_acc = ranking_accuracy(model, test_images, test_labels, prompt_ids, prompt_mask, device)  # 最终评估
    elapsed = time.perf_counter() - started  # 耗时
    print(f"final ranking_acc={final_acc:.4f} elapsed={elapsed:.2f}s")  # 最终摘要


if __name__ == "__main__":  # 直接执行
    main()  # 运行
