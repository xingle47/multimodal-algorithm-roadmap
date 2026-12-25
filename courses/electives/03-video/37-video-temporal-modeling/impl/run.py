"""视频时序聚合与 tube masking 消融实验（合成移动方块，固定 seed）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改导入路径
import time  # 计时
from pathlib import Path  # 路径处理
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 导入函数式接口

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从本目录导入 core
from core import (  # 导入本目录实现
    DividedAttentionClassifier,  # divided attention 分类器
    FrameAverageClassifier,  # 帧平均分类器
    JointAttentionClassifier,  # joint attention 分类器
    MaskedAutoencoder,  # tube masking MAE
    NUM_CLASSES,  # 类别数
    P_PATCH,  # 每时间组 patch 数
    TemporalConvClassifier,  # 时间卷积分类器
    linear_probe_accuracy,  # 线性探针
    make_video_dataset,  # 合成视频数据
    masked_recon_mse,  # masked 重建误差
)  # 结束导入


def train_classifier(model: torch.nn.Module, videos: torch.Tensor, labels: torch.Tensor, steps: int = 200, batch_size: int = 48, lr: float = 3e-3) -> None:  # 训练分类器
    """随机 batch 交叉熵训练，固定步数。"""  # 函数说明
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 优化器
    model.train()  # 训练模式
    for step in range(steps):  # 训练循环
        index = torch.randint(0, videos.size(0), (batch_size,), device=videos.device)  # 随机 batch
        logits = model(videos[index])  # (B,num_classes)
        loss = F.cross_entropy(logits, labels[index])  # 交叉熵损失
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数


@torch.no_grad()  # 评估不记录梯度
def accuracy(model: torch.nn.Module, videos: torch.Tensor, labels: torch.Tensor) -> float:  # 评估分类准确率
    """在给定视频集上返回 top-1 准确率。"""  # 函数说明
    model.eval()  # 评估模式
    pred = model(videos).argmax(dim=1)  # 预测类别
    return (pred == labels).float().mean().item()  # 返回准确率


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device}")  # 打印设备
    start = time.perf_counter()  # 开始计时
    train_videos, train_labels = make_video_dataset(64, 7)  # 每类 64 条训练视频
    test_videos, test_labels = make_video_dataset(16, 8)  # 每类 16 条测试视频
    train_videos = train_videos.to(device)  # 训练视频移入设备
    train_labels = train_labels.to(device)  # 训练标签移入设备
    test_videos = test_videos.to(device)  # 测试视频移入设备
    test_labels = test_labels.to(device)  # 测试标签移入设备
    print(f"train video={tuple(train_videos.shape)} labels={tuple(train_labels.shape)} classes={NUM_CLASSES} patches_per_frame_group={P_PATCH}")  # 打印关键形状

    variants = (  # 四种时序聚合
        ("frame_avg", FrameAverageClassifier),  # 帧平均
        ("temporal_conv", TemporalConvClassifier),  # 时间卷积
        ("joint_attn", JointAttentionClassifier),  # joint space-time attention
        ("divided_attn", DividedAttentionClassifier),  # divided space-time attention
    )  # 结束变体表
    for name, model_cls in variants:  # 逐个训练对比
        torch.manual_seed(1)  # 各变体相同初始化种子
        model = model_cls().to(device)  # 实例化模型
        params = sum(p.numel() for p in model.parameters())  # 参数量
        train_classifier(model, train_videos, train_labels)  # 训练分类器
        acc = accuracy(model, test_videos, test_labels)  # 测试准确率
        print(f"{name:14s} params={params:6d} test_acc={acc:.4f}")  # 打印结果

    for ratio in (0.25, 0.5, 0.75):  # mask ratio 消融
        torch.manual_seed(2)  # 相同初始化种子
        mae = MaskedAutoencoder().to(device)  # 新的 MAE
        optimizer = torch.optim.Adam(mae.parameters(), lr=1e-3)  # 优化器
        generator = torch.Generator(device=device).manual_seed(123)  # mask 随机生成器
        mae.train()  # 训练模式
        for step in range(120):  # 训练循环
            index = torch.randint(0, train_videos.size(0), (32,), device=device)  # 随机 batch
            loss, _ = mae(train_videos[index], ratio, generator)  # tube masking 重建损失
            optimizer.zero_grad()  # 清空梯度
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
        train_features = mae.features(train_videos)  # (N,D) 冻结特征
        test_features = mae.features(test_videos)  # (N,D) 测试特征
        torch.manual_seed(7)  # 固定线性探针初始化
        probe_acc = linear_probe_accuracy(train_features, train_labels, test_features, test_labels)  # 线性探针准确率
        recon_mse = masked_recon_mse(mae, test_videos, ratio)  # masked token 重建 MSE
        print(f"mask_ratio={ratio:.2f} kept_tubes={round(P_PATCH * (1 - ratio))} recon_mse={recon_mse:.4f} linear_probe_acc={probe_acc:.4f}")  # 打印消融结果
    print(f"elapsed={time.perf_counter() - start:.2f}s")  # 打印耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
