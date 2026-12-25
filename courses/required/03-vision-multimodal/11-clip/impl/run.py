"""Train the tiny CLIP-style model on CIFAR-10 class-name captions.

Run from the repository root:
    .venv\\Scripts\\python courses\\05-clip\\impl\\run.py
"""

from pathlib import Path  # 定位数据文件
import time  # 统计运行时间
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 函数式损失
from core import MiniCLIP  # 导入同目录的核心模块


def build_text_batch(prompts: list[str], device: torch.device):  # 把文本 prompt 变成字符 id 和 mask
    chars = sorted(set("".join(prompts)))  # 所有出现过的字符组成词表
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 留给 padding，字符从 1 开始编号
    max_len = max(len(prompt) for prompt in prompts)  # 取最长 prompt 作为序列长度
    input_ids = torch.zeros((len(prompts), max_len), dtype=torch.long)  # 先全 0；0 会被当 padding
    attention_mask = torch.zeros((len(prompts), max_len), dtype=torch.float32)  # 有效位置标 1
    for row, prompt in enumerate(prompts):  # 逐条 prompt 填 id
        token_ids = [stoi[ch] for ch in prompt]  # 逐字符编号
        input_ids[row, : len(token_ids)] = torch.tensor(token_ids)  # 写到该行开头
        attention_mask[row, : len(token_ids)] = 1.0  # 前缀之外保持 0
    return input_ids.to(device), attention_mask.to(device), len(chars) + 1  # 返回 text ids、mask、词表大小


def zero_shot_accuracy(model: MiniCLIP, images: torch.Tensor, labels: torch.Tensor, text_ids, text_mask, device) -> float:  # 零样本分类评估
    model.eval()  # 关闭 dropout/BatchNorm 训练行为
    with torch.no_grad():  # 不记录梯度
        image_features = model.encode_image(images.to(device))  # (N,embed_dim)
        text_features = model.encode_text(text_ids, text_mask)  # (10,embed_dim)
        scale = model.logit_scale.exp().clamp(max=100.0)  # 温度缩放
        logits = scale * (image_features @ text_features.T)  # (N,10) 每张图对 10 个类别文本的相似度
        predictions = logits.argmax(dim=1)  # 取最相似类别
        correct = (predictions == labels.to(device)).sum().item()  # 统计命中
    return correct / labels.numel()  # 返回 top-1 accuracy


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定初始化/采样
    if torch.cuda.is_available():  # CUDA 可用时
        torch.cuda.manual_seed_all(1337)  # 固定 GPU 采样
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 本地小 CIFAR
    if not data_path.exists():  # 数据缺失时提示
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 运行数据准备脚本

    payload = torch.load(data_path, weights_only=True)  # 读取图像和标签
    train_images = payload["train_images"].float() / 255.0  # 转浮点
    test_images = payload["test_images"].float() / 255.0  # 测试图像
    train_labels = payload["train_labels"]  # 训练标签
    test_labels = payload["test_labels"]  # 测试标签
    classes = payload["classes"]  # CIFAR-10 的 10 个类别名

    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 逐通道均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 逐通道标准差
    train_images = (train_images - mean) / std  # 标准化训练图像
    test_images = (test_images - mean) / std  # 用训练统计量标准化测试图像

    prompts = [f"a photo of a {name}" for name in classes]  # 每个类别一段英文 caption
    text_ids, text_mask, vocab_size = build_text_batch(prompts, device)  # 文本侧 token
    class_indices = [torch.where(train_labels == class_id)[0] for class_id in range(len(classes))]  # 每个类别的训练样本下标

    model = MiniCLIP(vocab_size=vocab_size, embed_dim=128).to(device)  # 构造小 CLIP 并上设备
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)  # AdamW 优化器
    steps = 600  # 训练步数；每步一个类别一张图
    param_count = sum(p.numel() for p in model.parameters())  # 统计参数量

    print(f"device={device} train={tuple(train_images.shape)} test={tuple(test_images.shape)}")  # 打印数据形状
    print(f"params={param_count:,} vocab_size={vocab_size} prompts={len(prompts)}")  # 打印模型/词表规模
    print("prompt examples:", prompts[:2])  # 展示两个文本样例

    initial_acc = zero_shot_accuracy(model, test_images, test_labels, text_ids, text_mask, device)  # 未训练时的零样本准确率
    print(f"step=0000 test_acc={initial_acc:.4f}")  # 基线

    started = time.perf_counter()  # 计时
    for step in range(1, steps + 1):  # 训练循环
        model.train()  # 训练模式
        chosen = []  # 本轮选中的图片下标
        for indices in class_indices:  # 每个类别各取一张图
            pick = torch.randint(len(indices), (1,)).item()  # 随机挑一个下标
            chosen.append(indices[pick].item())  # 保存真实下标
        batch_indices = torch.tensor(chosen, dtype=torch.long)  # (10,) 下标张量
        images = train_images[batch_indices].to(device)  # (10,3,32,32) 图像 batch

        loss, _ = model(images, text_ids, text_mask)  # 一个类别一张图，配对关系是 0..9 的对角线
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新图像/文本编码器和温度

        if step % 50 == 0:  # 周期性打印训练指标
            acc = zero_shot_accuracy(model, test_images, test_labels, text_ids, text_mask, device)  # 同时看零样本表现
            scale = model.logit_scale.exp().clamp(max=100.0).item()  # 当前温度放缩因子
            print(f"step={step:04d} loss={loss.item():.4f} test_acc={acc:.4f} logit_scale={scale:.2f}")  # 训练/测试指标

    final_acc = zero_shot_accuracy(model, test_images, test_labels, text_ids, text_mask, device)  # 最终零样本准确率
    elapsed = time.perf_counter() - started  # 耗时
    print(f"final test_acc={final_acc:.4f} elapsed={elapsed:.2f}s")  # 最终摘要


if __name__ == "__main__":  # 直接执行
    main()  # 开始实验
