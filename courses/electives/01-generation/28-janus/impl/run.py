"""Train the tiny Janus decoupled-encoder model on CIFAR-10."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 损失
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniJanus  # 本目录模型


@torch.no_grad()  # 评估不记录梯度
def evaluate(model: MiniJanus, images: torch.Tensor, labels: torch.Tensor, device: torch.device):  # 同时测分类和重建
    model.eval()  # 评估模式
    correct = total = 0  # 分类计数
    mse_sum = 0.0  # MSE 累计
    element_count = 0  # 元素数
    for start in range(0, images.size(0), 128):  # 分批
        imgs = images[start : start + 128].to(device)  # 图像
        labs = labels[start : start + 128].to(device)  # 标签
        logits, recon, _, _, _ = model(imgs)  # 前向
        correct += (logits.argmax(dim=1) == labs).sum().item()  # 命中数
        total += labs.size(0)  # 样本数
        mse_sum += F.mse_loss(recon, imgs, reduction="sum").item()  # 重建设差平方和
        element_count += imgs.numel()  # 元素数
    return correct / total, mse_sum / element_count  # accuracy、MSE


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

    model = MiniJanus(d_model=64, n_heads=4, n_layers=2).to(device)  # 模型
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,}")  # 模型信息
    with torch.no_grad():  # 形状检查
        sample = train_images[:2].to(device)  # 取两个样本
        cls_logits, recon, u_tokens, g_tokens, sequence = model(sample)  # 前向
        print(f"u_tokens={tuple(u_tokens.shape)} g_tokens={tuple(g_tokens.shape)} merged={tuple(sequence.shape)} cls={tuple(cls_logits.shape)} recon={tuple(recon.shape)}")  # 输出 shape

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    global_step = 0  # 全局步
    started = time.perf_counter()  # 计时
    for epoch in range(1, 9):  # 8 个 epoch
        model.train()  # 训练模式
        running_loss = running_cls = running_recon = 0.0  # 累计
        seen = 0  # 样本数
        for images, labels in train_loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            cls_logits, recon, u_tokens, g_tokens, sequence = model(images)  # 前向
            cls_loss = F.cross_entropy(cls_logits, labels)  # 理解分类 loss
            recon_loss = F.mse_loss(recon, images)  # 生成重建 loss
            loss = cls_loss + recon_loss  # 两分支联合损失
            if global_step == 0:  # 首次 step 做分支梯度检查
                shared_param = next(model.blocks[0].parameters())  # 共享 Transformer 参数
                g_cls = torch.autograd.grad(cls_loss, shared_param, retain_graph=True)[0].norm().item()  # 分类对共享参数的梯度
                g_recon = torch.autograd.grad(recon_loss, shared_param, retain_graph=True)[0].norm().item()  # 重建对共享参数的梯度
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            if global_step == 0:  # 首次 step 输出分支梯度
                u_grad = sum(p.grad.norm().item() for p in model.understanding_encoder.parameters() if p.grad is not None)  # 理解编码器梯度范数
                g_grad = sum(p.grad.norm().item() for p in model.generation_encoder.parameters() if p.grad is not None)  # 生成编码器梯度范数
                print(f"grad_check step=0 shared_cls={g_cls:.6f} shared_recon={g_recon:.6f} understanding_enc={u_grad:.6f} generation_enc={g_grad:.6f}")  # 输出
            optimizer.step()  # 更新
            B = images.size(0)  # batch 大小
            running_loss += loss.item() * B  # 累计总损失
            running_cls += cls_loss.item() * B  # 累计分类损失
            running_recon += recon_loss.item() * B  # 累计重建损失
            seen += B  # 样本数
            global_step += 1  # 步数
        test_acc, test_mse = evaluate(model, test_images, test_labels, device)  # 评估
        print(f"epoch={epoch:02d} loss={running_loss/seen:.4f} cls={running_cls/seen:.4f} recon={running_recon/seen:.4f} test_acc={test_acc:.4f} test_mse={test_mse:.4f}")  # 输出
    elapsed = time.perf_counter() - started  # 耗时
    print(f"RESULT test_acc={test_acc:.4f} test_mse={test_mse:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
