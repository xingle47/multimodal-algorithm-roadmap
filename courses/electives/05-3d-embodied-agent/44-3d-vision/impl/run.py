"""训练最小 NeRF 并验证点云置换不变池化。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import math  # PSNR 使用 log10
import sys  # 修改模块搜索路径
import time  # 计时
from pathlib import Path  # 定位本文件目录
import torch  # 导入 PyTorch
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从同目录导入 core
from core import (  # 导入本目录实现
    FlattenClassifier,  # 展平基线
    NeRF,  # NeRF MLP
    PointNetClassifier,  # 点云分类器
    make_camera_views,  # 合成多视角
    make_point_clouds,  # 合成点云
    permutation_error,  # 置换误差
    permute_point_clouds,  # 随机置换
    point_accuracy,  # 点云准确率
    render_view,  # 渲染整图
    total_params,  # 参数量
    train_nerf,  # 训练 NeRF
    train_point_classifier,  # 训练点云分类器
)  # 结束导入


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选设备
    start = time.perf_counter()  # 开始计时

    image_size = 16  # 渲染分辨率
    focal = 12.5  # 焦距（像素）
    n_views = 6  # 视角数
    near, far, n_samples = 1.5, 4.5, 48  # 射线范围与采样数
    views = make_camera_views(n_views, image_size, focal, seed=1)  # 合成多视角
    rays_o = torch.cat([view[0] for view in views]).to(device)  # 所有射线原点
    rays_d = torch.cat([view[1] for view in views]).to(device)  # 所有射线方向
    colors = torch.cat([view[2] for view in views]).to(device)  # 解析目标颜色
    print(f"device={device} views={n_views} image={image_size}x{image_size} rays={tuple(rays_o.shape)} samples={n_samples}")  # 打印数据形状
    model = NeRF().to(device)  # 最小 NeRF
    print(f"nerf params={total_params(model)}")  # 参数量
    losses = train_nerf(model, rays_o, rays_d, colors, steps=200, batch=512, lr=5e-4, near=near, far=far, n_samples=n_samples, seed=2)  # 训练
    print(f"nerf loss {losses[0]:.4f}->{losses[-1]:.4f}")  # loss 下降
    rendered = render_view(model, views[0][0].to(device), views[0][1].to(device), near, far, n_samples, image_size)  # 渲染第 0 个视角
    target = views[0][2].to(device).view(image_size, image_size, 3)  # 目标图
    mse = ((rendered - target) ** 2).mean().item()  # 渲染 MSE
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-10))  # PSNR
    print(f"render shape={tuple(rendered.shape)} mse={mse:.4f} psnr={psnr:.2f}dB")  # 渲染检查

    train_points, train_labels = make_point_clouds(400, 64, seed=3)  # 训练点云
    test_points, test_labels = make_point_clouds(200, 64, seed=4)  # 测试点云
    train_points, train_labels = train_points.to(device), train_labels.to(device)  # 迁到设备
    test_points, test_labels = test_points.to(device), test_labels.to(device)  # 迁到设备
    print(f"pointcloud train={tuple(train_points.shape)} test={tuple(test_points.shape)}")  # 点云形状
    models = {  # 三种池化对照
        "max": PointNetClassifier(pool="max"),  # 最大池化
        "mean": PointNetClassifier(pool="mean"),  # 平均池化
        "flatten": FlattenClassifier(n_points=64),  # 固定顺序基线
    }  # 结束模型字典
    permuted_test = permute_point_clouds(test_points, seed=7)  # 置换后的测试集
    for name, point_model in models.items():  # 逐个训练评估
        point_model = point_model.to(device)  # 迁到设备
        point_losses = train_point_classifier(point_model, train_points, train_labels, steps=150, batch=64, lr=1e-3, seed=5)  # 训练
        accuracy = point_accuracy(point_model, test_points, test_labels)  # 原顺序准确率
        permuted_accuracy = point_accuracy(point_model, permuted_test, test_labels)  # 置换后准确率
        print(f"pool={name:7s} params={total_params(point_model)} acc={accuracy:.3f} acc_permuted={permuted_accuracy:.3f} loss={point_losses[0]:.3f}->{point_losses[-1]:.3f}")  # 打印
    print(f"permutation_error max={permutation_error(models['max'].encoder, test_points, seed=7):.2e} mean={permutation_error(models['mean'].encoder, test_points, seed=7):.2e} flatten={permutation_error(models['flatten'], test_points, seed=7):.2e}")  # 置换不变性
    print(f"elapsed={time.perf_counter() - start:.2f}s")  # 耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
