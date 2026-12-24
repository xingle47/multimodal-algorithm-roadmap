"""SimCLR 两视图对比学习、线性 probe、监督基线与 MAE mask 消融（CIFAR-10 子集）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改导入路径
import time  # 计时
from pathlib import Path  # 定位文件
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵与归一化

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 导入同目录 core
from core import (  # 本目录实现
    PatchMAE,  # 最小 MAE
    ProjectionHead,  # SimCLR 投影头
    SmallCNN,  # 小卷积编码器
    augment,  # 单视图增强
    extract_features,  # 提取特征
    fit_linear_probe,  # 线性 probe
    info_nce_loss,  # InfoNCE
    nt_xent_loss,  # NT-Xent
    patchify,  # patch 切分
    random_visible_indices,  # 可见 patch 下标
    two_views,  # 两视图增强
)  # 结束导入


def load_subset(  # 读取 CIFAR-10 tiny 子集
    path: Path,  # 数据文件
    n_train: int,  # 训练子集大小
    n_test: int,  # 测试子集大小
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回四元组
    blob = torch.load(path, map_location="cpu", weights_only=False)  # 只加载张量
    train_x = blob["train_images"][:n_train].float() / 255.0  # (N,3,32,32) 归一到 [0,1]
    train_y = blob["train_labels"][:n_train].long()  # (N,)
    test_x = blob["test_images"][:n_test].float() / 255.0  # (M,3,32,32)
    test_y = blob["test_labels"][:n_test].long()  # (M,)
    return train_x, train_y, test_x, test_y  # 返回四个张量


def normalize(images: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:  # 标准化
    return (images - mean) / std  # 逐像素归一化


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device}")  # 打印设备
    data_path = Path(__file__).resolve().parents[3] / "data" / "cifar10_tiny.pt"  # 仓库数据路径
    train_x, train_y, test_x, test_y = load_subset(data_path, 1024, 256)  # 最小子集
    train_x = train_x.to(device)  # 移到设备
    train_y = train_y.to(device)  # 移到设备
    test_x = test_x.to(device)  # 移到设备
    test_y = test_y.to(device)  # 移到设备
    print(f"data train={tuple(train_x.shape)} test={tuple(test_x.shape)} classes={int(train_y.max()) + 1}")  # 数据形状
    mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)  # 归一化均值
    std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)  # 归一化标准差

    encoder = SmallCNN(width=32).to(device)  # 卷积编码器
    projection = ProjectionHead(encoder.feature_dim, 64).to(device)  # 投影头
    optimizer = torch.optim.Adam(  # 联合优化编码器与投影头
        list(encoder.parameters()) + list(projection.parameters()),  # 两组参数
        lr=1e-3,  # 学习率
    )  # 结束优化器
    contrastive_gen = torch.Generator(device=device).manual_seed(123)  # 增强随机源
    contrastive_steps = 60  # 对比训练步数
    batch_size = 128  # 批大小
    encoder.train()  # 训练模式
    projection.train()  # 训练模式
    start_time = time.perf_counter()  # 开始计时
    for step in range(contrastive_steps):  # 对比训练循环
        index = torch.randint(0, train_x.size(0), (batch_size,), device=device)  # 随机 batch
        views = two_views(train_x[index], generator=contrastive_gen)  # 两个增强视图
        view1 = normalize(views[0], mean, std)  # 标准化视图 1
        view2 = normalize(views[1], mean, std)  # 标准化视图 2
        z1 = projection(encoder(view1))  # (B,64)
        z2 = projection(encoder(view2))  # (B,64)
        loss = nt_xent_loss(z1, z2, temperature=0.2)  # NT-Xent
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        if step in (0, contrastive_steps // 2, contrastive_steps - 1):  # 打印三个节点
            single = info_nce_loss(z1, z2, 0.2).item()  # 单向 InfoNCE
            symmetric = 0.5 * (single + info_nce_loss(z2, z1, 0.2).item())  # 双向平均
            print(  # 打印损失与形状
                f"contrastive step={step:02d} nt_xent={loss.item():.4f} "  # 对称损失
                f"info_nce={single:.4f} sym={symmetric:.4f} "  # 单向与双向
                f"view={tuple(view1.shape)} feature=({batch_size},{encoder.feature_dim}) proj={tuple(z1.shape)} sim=(256,256)"  # 形状
            )  # 结束打印
    contrastive_time = time.perf_counter() - start_time  # 对比训练耗时

    encoder.eval()  # 冻结编码器
    train_norm = normalize(train_x, mean, std)  # 干净训练图
    test_norm = normalize(test_x, mean, std)  # 干净测试图
    train_features = extract_features(encoder, train_norm)  # (1024,128)
    test_features = extract_features(encoder, test_norm)  # (256,128)
    probe_train, probe_test = fit_linear_probe(  # 线性 probe
        train_features,  # 训练特征
        train_y,  # 训练标签
        test_features,  # 测试特征
        test_y,  # 测试标签
        num_classes=10,  # 类别数
        steps=300,  # probe 步数
        lr=0.05,  # 学习率
    )  # 结束 probe
    print(f"linear_probe train_acc={probe_train:.4f} test_acc={probe_test:.4f} contrastive_time={contrastive_time:.1f}s")  # 打印 probe 精度

    supervised = SmallCNN(width=32).to(device)  # 监督基线编码器
    supervised_head = torch.nn.Linear(supervised.feature_dim, 10).to(device)  # 监督分类头
    supervised_optimizer = torch.optim.Adam(  # 监督优化器
        list(supervised.parameters()) + list(supervised_head.parameters()),  # 参数
        lr=1e-3,  # 学习率
    )  # 结束优化器
    supervised_gen = torch.Generator(device=device).manual_seed(456)  # 监督增强随机源
    supervised.train()  # 训练模式
    for step in range(contrastive_steps):  # 与对比训练相同步数
        index = torch.randint(0, train_x.size(0), (batch_size,), device=device)  # 随机 batch
        view = normalize(augment(train_x[index], generator=supervised_gen), mean, std)  # 单视图增强
        features = supervised(view)  # (B,128)
        logits = supervised_head(features)  # (B,10)
        ce_loss = F.cross_entropy(logits, train_y[index])  # 监督交叉熵
        supervised_optimizer.zero_grad()  # 清空梯度
        ce_loss.backward()  # 反向传播
        supervised_optimizer.step()  # 更新参数
        if step in (0, contrastive_steps - 1):  # 打印首尾 loss
            print(f"supervised step={step:02d} ce={ce_loss.item():.4f} feature={tuple(features.shape)}")  # 打印
    supervised.eval()  # 评估模式
    with torch.no_grad():  # 不记录梯度
        supervised_train_acc = (supervised_head(supervised(train_norm)).argmax(dim=1) == train_y).float().mean().item()  # 训练精度
        supervised_test_acc = (supervised_head(supervised(test_norm)).argmax(dim=1) == test_y).float().mean().item()  # 测试精度
    print(f"supervised train_acc={supervised_train_acc:.4f} test_acc={supervised_test_acc:.4f}")  # 打印监督精度

    patches = patchify(train_x, patch_size=8)  # (1024,16,192)
    print(f"mae patches={tuple(patches.shape)} mask_ratio -> masked_mse")  # 打印 patch 形状
    for mask_ratio in (0.25, 0.5, 0.75):  # 三种 mask 比例
        mae = PatchMAE(patches.size(-1), patches.size(1), hidden=128).to(device)  # 新建 MAE
        mae_optimizer = torch.optim.Adam(mae.parameters(), lr=1e-3)  # 优化器
        mae_gen = torch.Generator(device=device).manual_seed(789)  # mask 随机源
        for step in range(300):  # 训练 300 步
            index = torch.randint(0, patches.size(0), (batch_size,), device=device)  # 随机 batch
            batch_patches = patches[index]  # (B,16,192)
            visible_idx, mask = random_visible_indices(  # 随机可见 patch
                batch_patches.size(0),  # 批大小
                patches.size(1),  # patch 总数
                mask_ratio,  # mask 比例
                generator=mae_gen,  # 随机源
                device=device,  # 设备
            )  # 结束采样
            mae_loss, reconstruction = mae(batch_patches, visible_idx, mask)  # 只重建被 mask 的 patch
            mae_optimizer.zero_grad()  # 清空梯度
            mae_loss.backward()  # 反向传播
            mae_optimizer.step()  # 更新参数
        print(f"mae mask_ratio={mask_ratio:.2f} visible={visible_idx.size(1)}/{patches.size(1)} masked_mse={mae_loss.item():.4f} recon={tuple(reconstruction.shape)}")  # 打印结果


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
