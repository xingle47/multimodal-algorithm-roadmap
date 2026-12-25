"""DreamFusion 的 toy 机制实验入口。

从仓库根目录运行：
    .venv\\\\Scripts\\\\python.exe courses\\\\electives\\\\05-3d-embodied-agent\\\\45-3d-generation-sim\\\\impl\\\\run.py

实验包含两件事：
1. 用可微点云渲染器做多视角监督拟合，验证「渲染 + 反传」这条几何优化链路；
2. 用由训练视角图像构成的 GMM 2D 先验做 toy SDS，只通过噪声残差优化点云，
   对照 DreamFusion 的 score distillation sampling 核心机制。
"""

from __future__ import annotations  # 允许类型注解延迟求值

import math  # 导入 sin/cos/pi/log10，用于视角采样和 PSNR 计算
import time  # 导入 time，记录总耗时
import torch  # 导入 PyTorch 主包

from core import (  # 从同目录 core.py 导入实验组件
    chamfer_distance,  # 对称 Chamfer 距离，衡量几何差异
    fibonacci_sphere,  # 单位球面均匀采样
    image_mse,  # 图像 MSE
    make_pixel_grid,  # 像素中心坐标
    make_schedule,  # 累积噪声表
    render_views,  # 批量可微渲染
    sds_surrogate,  # SDS 代理损失
)  # 结束 core 组件导入


def main() -> None:  # 实验主流程
    start_time = time.time()  # 记录起始时间
    seed = 2023  # 固定随机种子，保证结果可复现
    torch.manual_seed(seed)  # 设置 CPU 随机种子
    if torch.cuda.is_available():  # 如果 GPU 可用
        torch.cuda.manual_seed_all(seed)  # 同时设置所有 GPU 的随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU 可用则自动切换，否则用 CPU

    height = 24  # 渲染图像高度
    width = 24  # 渲染图像宽度
    n_points = 128  # 点云点数
    n_t = 100  # 扩散噪声步数
    sigma = 0.075  # 高斯 splat 带宽
    prior_std = 0.05  # GMM 先验每个分量的标准差
    n_train_views = 48  # 训练视角数量
    n_eval_views = 12  # 评估视角数量
    direct_steps = 250  # 直接图像监督的优化步数
    sds_steps = 400  # SDS 的优化步数
    batch_views = 8  # 每一步随机采样的视角数
    n_tp = n_train_views + 1  # linspace 取点个数，最后去掉重复端点
    n_ep = n_eval_views + 1  # 评估视角同样多取一个点
    train_az = torch.linspace(0.0, 2.0 * math.pi, n_tp, device=device)[:-1]  # 训练方位角均匀分布
    train_el = 0.35 * torch.sin(7.0 * train_az + 0.5)  # 训练俯仰角在正负 0.35 之间变化
    eval_az = torch.linspace(0.0, 2.0 * math.pi, n_ep, device=device)[:-1] + 0.13  # 评估方位角整体偏移，避免和训练重合
    eval_el = 0.2 * torch.cos(2.0 * eval_az)  # 评估俯仰角

    grid = make_pixel_grid(height, width).to(device)  # (H*W,2) 像素坐标
    gt_points = (fibonacci_sphere(n_points) * torch.tensor([1.35, 0.85, 1.0])).to(device)  # 目标点云：椭球表面
    init_points = (fibonacci_sphere(n_points) * 1.0).to(device)  # 初始点云：单位球面

    with torch.no_grad():  # 目标图像只做前向，不需要梯度
        train_targets = render_views(gt_points, train_az, train_el, grid, height, width, sigma)  # (48,3,24,24) 训练目标视图
        eval_targets = render_views(gt_points, eval_az, eval_el, grid, height, width, sigma)  # (12,3,24,24) 评估目标视图

    alpha_bar = make_schedule(n_t).to(device)  # (T,) 累积噪声表
    prior_modes = (train_targets * 2.0 - 1.0).reshape(n_train_views, -1)  # (48,1728) GMM 先验均值，归一化到 [-1,1]
    prior_dim = prior_modes.shape[1]  # 展平后的图像维度 3*H*W
    gen_direct = torch.Generator(device=device)  # 直接监督阶段的随机数生成器
    gen_direct.manual_seed(seed + 2)  # 给直接监督阶段设置独立种子
    gen_sds = torch.Generator(device=device)  # SDS 阶段的随机数生成器
    gen_sds.manual_seed(seed + 3)  # 给 SDS 阶段设置独立种子

    print(f"device={device} seed={seed}")  # 打印设备与种子
    print(f"points={n_points} image={height}x{width} views_train={n_train_views} views_eval={n_eval_views}")  # 打印规模
    print(f"point_params={n_points * 3:,} prior_modes={n_train_views} prior_dim={prior_dim} noise_steps={n_t} prior_std={prior_std}")  # 打印参数/先验规模
    print(f"init_average_chamfer={chamfer_distance(init_points, gt_points).item():.4f}")  # 初始几何误差

    def evaluate(points: torch.Tensor, label: str) -> tuple[float, float]:  # 在固定评估视角上算图像与几何指标
        with torch.no_grad():  # 评估不需要梯度
            rendered = render_views(points, eval_az, eval_el, grid, height, width, sigma)  # (12,3,24,24) 评估视角渲染
            mse_value = image_mse(rendered, eval_targets).item()  # 图像重建 MSE
            chamfer = chamfer_distance(points, gt_points).item()  # 点云 Chamfer 距离
            psnr = 10.0 * math.log10(1.0 / max(mse_value, 1e-12))  # 峰值信噪比，峰值取 1.0
        print(f"[{label}] image_mse={mse_value:.5f} psnr={psnr:.2f}dB chamfer={chamfer:.4f}")  # 同一行输出
        return mse_value, chamfer  # 返回两个指标

    evaluate(init_points, "init")  # 初始状态

    # ---- 第 1 步（监督基线）：用目标视图 MSE 直接优化点云 ----
    points_direct = torch.nn.Parameter(init_points.clone())  # 可学习的点云
    optimizer_direct = torch.optim.Adam([points_direct], lr=0.01)  # 监督拟合优化器
    for step in range(direct_steps):  # 逐 step 优化
        index = torch.randint(0, n_train_views, (batch_views,), generator=gen_direct, device=device)  # 随机训练视角
        rendered = render_views(points_direct, train_az[index], train_el[index], grid, height, width, sigma)  # (8,3,24,24) 直接监督的渲染
        loss = image_mse(rendered, train_targets[index])  # 多视角图像 MSE
        optimizer_direct.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 通过渲染器反传到点坐标
        optimizer_direct.step()  # 更新点云
        if step % 50 == 0 or step == direct_steps - 1:  # 周期性打印
            print(f"[direct] step={step:04d} loss={loss.item():.5f}")  # 当前 batch 监督损失
    evaluate(points_direct.detach(), "direct_fit")  # 监督拟合后的评估

    # ---- 第 2 步（SDS）：只通过 toy 2D 先验的噪声残差优化点云 ----
    points_sds = torch.nn.Parameter(init_points.clone())  # 另一份可学习点云
    optimizer_sds = torch.optim.Adam([points_sds], lr=0.003)  # SDS 优化器
    for step in range(sds_steps):  # 逐 step 做 score distillation
        index = torch.randint(0, n_train_views, (batch_views,), generator=gen_sds, device=device)  # 随机相机视角
        rendered = render_views(points_sds, train_az[index], train_el[index], grid, height, width, sigma)  # (8,3,24,24) SDS 的渲染
        normalized = rendered * 2.0 - 1.0  # 转到 [-1,1] 匹配先验和 SDS 的输入范围
        surrogate = sds_surrogate(normalized, prior_modes, alpha_bar, prior_std, gen_sds)  # SDS 代理损失
        optimizer_sds.zero_grad(set_to_none=True)  # 清空梯度
        surrogate.backward()  # 梯度方向约为 w(t)(epsilon_hat-epsilon) * d x / d theta
        optimizer_sds.step()  # 更新点云
        if step % 100 == 0 or step == sds_steps - 1:  # 周期性打印
            print(f"[sds] step={step:04d} surrogate={surrogate.item():.5f}")  # 打印代理损失
    evaluate(points_sds.detach(), "sds_fit")  # SDS 后的评估

    print(f"elapsed={time.time() - start_time:.1f}s")  # 总耗时


if __name__ == "__main__":  # 直接执行脚本时才运行 main
    main()  # 启动实验
