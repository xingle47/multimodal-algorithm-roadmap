"""Train the tiny MPO preference model on CIFAR-10 class prompts."""

from __future__ import annotations  # 允许延迟类型注解
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
from core import MiniMPO, mpo_loss  # 本目录模型和损失


def make_text_batch(prompts: list[str], device: torch.device):  # 字符级 prompt -> ids、mask、词表大小
    chars = sorted(set("".join(prompts)))  # 词表
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 留给 padding
    max_len = max(len(prompt) for prompt in prompts)  # 最长 prompt
    ids = torch.zeros((len(prompts), max_len), dtype=torch.long)  # 初始化
    mask = torch.zeros((len(prompts), max_len), dtype=torch.float32)  # 有效位
    for row, prompt in enumerate(prompts):  # 逐条编码
        token_ids = [stoi[ch] for ch in prompt]  # 字符转 id
        ids[row, : len(token_ids)] = torch.tensor(token_ids)  # 填入
        mask[row, : len(token_ids)] = 1.0  # 标记有效
    return ids.to(device), mask.to(device), len(chars) + 1  # 返回


def ranking_accuracy(model: MiniMPO, images: torch.Tensor, labels: torch.Tensor, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor, device: torch.device) -> float:  # 10 类匹配准确率
    model.eval()  # 评估模式
    num_classes = prompt_ids.size(0)  # 10 个 prompt
    correct = 0  # 正确数
    total = 0  # 总数
    with torch.no_grad():  # 关闭梯度
        for start in range(0, images.size(0), 64):  # 分批
            batch = images[start : start + 64].to(device)  # 当前图像
            labels_batch = labels[start : start + 64].to(device)  # 当前标签
            B = batch.size(0)  # 批大小
            repeated = batch.repeat_interleave(num_classes, dim=0)  # 每张图复制 10 次
            ids = prompt_ids.repeat(B, 1)  # 10 个文本重复 B 次
            masks = prompt_mask.repeat(B, 1)  # mask 同步
            scores = model.score(repeated, ids, masks).view(B, num_classes)  # (B,10)
            correct += (scores.argmax(dim=1) == labels_batch).sum().item()  # 命中
            total += B  # 样本数
    return correct / total  # 准确率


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

    prompts = [f"a photo of a {name}" for name in classes]  # 10 条类文本
    prompt_ids, prompt_mask, vocab_size = make_text_batch(prompts, device)  # token 化
    model = MiniMPO(vocab_size=vocab_size, d_model=64).to(device)  # 构建模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    batch_size = 32  # 批大小
    steps = 500  # 训练步数
    beta = 10.0  # 偏好温度
    params = sum(p.numel() for p in model.parameters())  # 参数量

    print(f"device={device} train={tuple(train_images.shape)} test={tuple(test_images.shape)}")  # 数据形状
    print(f"params={params:,} beta={beta}")  # 模型规模
    initial_acc = ranking_accuracy(model, test_images, test_labels, prompt_ids, prompt_mask, device)  # 初始 10 类匹配
    print(f"step=0000 ranking_acc={initial_acc:.4f}")  # 初始准确率

    started = time.perf_counter()  # 计时
    for step in range(1, steps + 1):  # 训练循环
        model.train()  # 训练模式
        chosen_idx = torch.randint(0, train_images.size(0), (batch_size,))  # 随机图像
        images = train_images[chosen_idx].to(device)  # (B,3,32,32)
        labels = train_labels[chosen_idx].to(device)  # (B,)
        offsets = torch.randint(1, len(classes), (batch_size,), device=device)  # 非零偏移
        negative_labels = (labels + offsets) % len(classes)  # 错误类
        chosen_ids = prompt_ids[labels]  # 正确文本
        chosen_mask = prompt_mask[labels]  # 正确 mask
        rejected_ids = prompt_ids[negative_labels]  # 错误文本
        rejected_mask = prompt_mask[negative_labels]  # 错误 mask
        chosen_scores = model.score(images, chosen_ids, chosen_mask)  # 正样本分数
        rejected_scores = model.score(images, rejected_ids, rejected_mask)  # 负样本分数
        loss = mpo_loss(chosen_scores, rejected_scores, beta)  # 偏好损失
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新

        if step % 50 == 0:  # 周期性评估
            acc = ranking_accuracy(model, test_images, test_labels, prompt_ids, prompt_mask, device)  # 10 类匹配
            print(f"step={step:04d} loss={loss.item():.4f} ranking_acc={acc:.4f}")  # 打印

    final_acc = ranking_accuracy(model, test_images, test_labels, prompt_ids, prompt_mask, device)  # 最终评估
    elapsed = time.perf_counter() - started  # 耗时
    print(f"final ranking_acc={final_acc:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
