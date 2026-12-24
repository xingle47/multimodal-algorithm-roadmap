"""合成指针任务上对比 early concat / late fusion / Perceiver latent bottleneck。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改导入路径
from pathlib import Path  # 定位本目录
import torch  # 导入 PyTorch
import torch.nn.functional as F  # one_hot 与交叉熵

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 导入同目录 core
from core import (  # 本目录实现
    EarlyFusion,  # 早融合
    LateFusion,  # 晚融合
    LatentBottleneckFusion,  # latent bottleneck
)  # 结束导入

N_IMG = 2  # 图像 token 数
N_TXT = 2  # 文本 token 数
TOKEN_DIM = 8  # 每个 token 的维度


def make_pointer_batch(  # 合成指针任务：图像指向位置，文本给出该位置的 bit
    batch_size: int,  # 批大小
    generator: torch.Generator,  # CPU 随机数生成器
    device: torch.device,  # 设备
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回 (图像, 文本, 标签)
    pointer = torch.randint(0, N_TXT, (batch_size,), generator=generator)  # (B,) 被指向的位置 p
    image_tokens = 0.1 * torch.randn(batch_size, N_IMG, TOKEN_DIM, generator=generator)  # 图像背景噪声
    image_tokens[:, 0, :N_TXT] = F.one_hot(pointer, N_TXT).float()  # 图像 token 0 写入 one-hot(p)
    ranks = torch.rand(batch_size, N_TXT, generator=generator).argsort(dim=1)  # 每样本随机排列位置
    bits = torch.zeros(batch_size, N_TXT)  # 先清零
    bits.scatter_(1, ranks[:, : N_TXT // 2], 1.0)  # 每样本固定一半位置为 1，消除均值捷径
    text_tokens = 0.1 * torch.randn(batch_size, N_TXT, TOKEN_DIM, generator=generator)  # 文本背景噪声
    text_tokens[:, :, 0] = bits  # 文本第 0 维存 bit
    labels = bits.gather(1, pointer.unsqueeze(1)).squeeze(1).long()  # 标签 = text[p]
    return image_tokens.to(device), text_tokens.to(device), labels.to(device)  # 移到设备


def count_parameters(model: torch.nn.Module) -> int:  # 参数量
    return sum(p.numel() for p in model.parameters())  # 累加


def train_model(  # 用固定训练集训练
    model: torch.nn.Module,  # 模型
    train_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],  # (图像, 文本, 标签)
    steps: int,  # 训练步数
    batch_size: int,  # 批大小
    device: torch.device,  # 设备
    seed: int,  # 采样随机种子
    lr: float = 2e-3,  # 学习率
) -> tuple[float, float]:  # 返回 (首步 loss, 末步 loss)
    train_images, train_texts, train_labels = train_data  # 拆开训练集
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam
    generator = torch.Generator().manual_seed(seed)  # CPU 上采样下标，保证跨设备一致
    first_loss = 0.0  # 首步 loss
    last_loss = 0.0  # 末步 loss
    model.train()  # 训练模式
    for step in range(steps):  # 训练循环
        index = torch.randint(0, train_images.size(0), (batch_size,), generator=generator)  # 随机 batch 下标
        index = index.to(device)  # 移到设备
        logits = model(train_images[index], train_texts[index])  # (B,2)
        loss = F.cross_entropy(logits, train_labels[index])  # 交叉熵
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        if step == 0:  # 记录首步
            first_loss = loss.item()  # 保存
        last_loss = loss.item()  # 保存末步
    return first_loss, last_loss  # 返回两端的 loss


@torch.no_grad()  # 评估不需要梯度
def evaluate(  # 固定测试集精度
    model: torch.nn.Module,  # 模型
    eval_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],  # (图像, 文本, 标签)
) -> float:  # 返回准确率
    eval_images, eval_texts, eval_labels = eval_data  # 拆开测试集
    model.eval()  # 评估模式
    predictions = model(eval_images, eval_texts).argmax(dim=1)  # (N,)
    return (predictions == eval_labels).float().mean().item()  # 准确率


def run_one(  # 训练一个模型并打印结果
    name: str,  # 模型名
    model: torch.nn.Module,  # 模型
    train_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],  # 训练集
    eval_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],  # 测试集
    steps: int,  # 训练步数
    batch_size: int,  # 批大小
    device: torch.device,  # 设备
) -> None:  # 无返回
    first_loss, last_loss = train_model(model, train_data, steps, batch_size, device, seed=123)  # 训练
    accuracy = evaluate(model, eval_data)  # 测试精度
    print(f"{name} params={count_parameters(model)} loss={first_loss:.3f}->{last_loss:.3f} test_acc={accuracy:.3f}")  # 打印


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device}")  # 打印设备
    train_gen = torch.Generator().manual_seed(123)  # 训练集随机源
    train_data = make_pointer_batch(4096, train_gen, device)  # 固定训练集
    eval_gen = torch.Generator().manual_seed(999)  # 测试集随机源
    eval_data = make_pointer_batch(512, eval_gen, device)  # 固定测试集
    print("synthetic pointer task: image token0 = one-hot(p), text[p] = bit, label = bit; neither modality alone suffices")  # 任务说明
    early_probe = EarlyFusion(TOKEN_DIM, 2, n_img=N_IMG, n_txt=N_TXT).to(device)  # 仅用于打印形状
    latent_probe = LatentBottleneckFusion(TOKEN_DIM, 2, n_latents=8, n_img=N_IMG, n_txt=N_TXT).to(device)  # 仅用于打印形状
    sample_images, sample_texts, _ = eval_data  # 取测试集样本
    with torch.no_grad():  # 只计算形状
        image_embed, text_embed = early_probe.embed(sample_images[:4], sample_texts[:4])  # (4,8,32)
        concatenated = torch.cat([image_embed, text_embed], dim=1)  # (4,16,32)
        latent_batch = latent_probe.latents.unsqueeze(0).expand(4, -1, -1)  # (4,8,32)
    print(f"shapes image={tuple(sample_images[:4].shape)} text={tuple(sample_texts[:4].shape)} early={tuple(concatenated.shape)} latent={tuple(latent_batch.shape)}")  # 打印形状
    steps = 400  # 训练步数
    batch_size = 64  # 批大小
    run_one("early_concat", EarlyFusion(TOKEN_DIM, 2, n_img=N_IMG, n_txt=N_TXT).to(device), train_data, eval_data, steps, batch_size, device)  # 早融合
    run_one("late_fusion", LateFusion(TOKEN_DIM, 2).to(device), train_data, eval_data, steps, batch_size, device)  # 晚融合
    for n_latents in (1, 2, 4, 8, 16):  # latent 数量消融
        model = LatentBottleneckFusion(TOKEN_DIM, 2, n_latents=n_latents, n_img=N_IMG, n_txt=N_TXT).to(device)  # 构造模型
        run_one(f"latent_bottleneck_L{n_latents}", model, train_data, eval_data, steps, batch_size, device)  # 训练评估


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
