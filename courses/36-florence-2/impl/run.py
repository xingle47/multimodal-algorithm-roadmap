"""Train task-token seq2seq Florence-2 miniature on CIFAR-10."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniFlorence2  # 本目录模型


PAD = 0  # padding
EOS = 1  # 序列结束
CLS_TASK = 2  # 分类任务 prompt token
DESC_TASK = 3  # 描述任务 prompt token
CLASS_BASE = 4  # 10 个类名 word token: 4..13
ANIMAL = 14  # animal word token
VEHICLE = 15  # vehicle word token
VOCAB_SIZE = 16  # 总词表
ANIMAL_IDS = torch.tensor([2, 3, 4, 5, 6, 7])  # bird/cat/deer/dog/frog/horse


def make_task_batch(labels: torch.Tensor, task: int, device: torch.device):  # 构造任务输入与目标
    labels = labels.to(device)  # 上设备
    class_tokens = CLASS_BASE + labels  # 分类 word token
    is_animal = torch.isin(labels, ANIMAL_IDS.to(device))  # 是否动物
    group_tokens = torch.where(is_animal, torch.full_like(labels, ANIMAL), torch.full_like(labels, VEHICLE))  # group token
    B = labels.size(0)  # batch 大小
    if task == 0:  # <CLS>: 输出一个 class word + EOS
        decoder_in = torch.stack([torch.full((B,), CLS_TASK, dtype=torch.long, device=device), class_tokens], dim=1)  # (B,2)
        target = torch.stack([class_tokens, torch.full((B,), EOS, dtype=torch.long, device=device)], dim=1)  # (B,2)
    else:  # <DESC>: 输出 group word + class word + EOS
        decoder_in = torch.stack([  # decoder 输入
            torch.full((B,), DESC_TASK, dtype=torch.long, device=device),  # task prompt
            group_tokens,  # 已见 group word（teacher forcing）
            class_tokens,  # 已见 class word
        ], dim=1)  # (B,3)
        target = torch.stack([  # decoder 目标
            group_tokens,  # 预测 group word
            class_tokens,  # 预测 class word
            torch.full((B,), EOS, dtype=torch.long, device=device),  # 预测 EOS
        ], dim=1)  # (B,3)
    return decoder_in, target, class_tokens, group_tokens  # 返回


@torch.no_grad()  # 评估不记录梯度
def evaluate(model: MiniFlorence2, images: torch.Tensor, labels: torch.Tensor, device: torch.device):  # 计算两个任务的生成准确率
    model.eval()  # 评估模式
    class_ok = class_seq_ok = desc_pair_ok = desc_seq_ok = total = 0  # 计数
    for start in range(0, images.size(0), 128):  # 分批
        imgs = images[start : start + 128].to(device)  # 图像
        labs = labels[start : start + 128].to(device)  # 标签
        class_tokens = CLASS_BASE + labs  # 目标 class token
        is_animal = torch.isin(labs, ANIMAL_IDS.to(device))  # 动物标记
        group_tokens = torch.where(is_animal, torch.full_like(labs, ANIMAL), torch.full_like(labs, VEHICLE))  # 目标 group token
        class_out = model.generate(imgs, CLS_TASK, max_new_tokens=2)  # [task, class, EOS]
        desc_out = model.generate(imgs, DESC_TASK, max_new_tokens=3)  # [task, group, class, EOS]
        class_ok += (class_out[:, 1] == class_tokens).sum().item()  # class 命中
        class_seq_ok += ((class_out[:, 1] == class_tokens) & (class_out[:, 2] == EOS)).sum().item()  # class+EOS
        desc_pair_ok += ((desc_out[:, 1] == group_tokens) & (desc_out[:, 2] == class_tokens)).sum().item()  # group+class
        desc_seq_ok += ((desc_out[:, 1] == group_tokens) & (desc_out[:, 2] == class_tokens) & (desc_out[:, 3] == EOS)).sum().item()  # 完整 3-token
        total += labs.size(0)  # 计数
    return class_ok / total, class_seq_ok / total, desc_pair_ok / total, desc_seq_ok / total  # 四个指标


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

    model = MiniFlorence2(vocab_size=VOCAB_SIZE, d_model=64, n_heads=4, max_len=8).to(device)  # 模型
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,} vocab={VOCAB_SIZE} task_tokens=(CLS=2,DESC=3)")  # 模型信息
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    step = 0  # 全局步
    started = time.perf_counter()  # 计时

    for epoch in range(1, 9):  # 8 个 epoch
        model.train()  # 训练模式
        running_loss = 0.0  # 累计损失
        seen = 0  # 样本计数
        for images, labels in train_loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            task = step % 2  # 交替两个任务
            decoder_in, target, _, _ = make_task_batch(labels, task, device)  # 任务序列
            logits = model(images, decoder_in)  # 前向
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), target.reshape(-1))  # 序列交叉熵
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            optimizer.step()  # 更新
            running_loss += loss.item() * images.size(0)  # 累计
            seen += images.size(0)  # 样本数
            step += 1  # 步数
            if step % 100 == 0:  # 周期性打印
                print(f"step={step:03d} task={task} loss={loss.item():.4f}")  # 当前损失
        class_acc, class_seq_acc, desc_pair_acc, desc_seq_acc = evaluate(model, test_images, test_labels, device)  # 评估
        print(f"epoch={epoch:02d} train_loss={running_loss/seen:.4f} class_acc={class_acc:.4f} class_seq={class_seq_acc:.4f} desc_pair={desc_pair_acc:.4f} desc_seq={desc_seq_acc:.4f}")  # 输出

    final = evaluate(model, test_images, test_labels, device)  # 最终评测
    elapsed = time.perf_counter() - started  # 耗时
    print(f"RESULT class_acc={final[0]:.4f} class_seq={final[1]:.4f} desc_pair={final[2]:.4f} desc_seq={final[3]:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
