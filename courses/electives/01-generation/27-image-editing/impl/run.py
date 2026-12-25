"""运行 2D 条件 DDPM 与零卷积控制分支实验。

Run from the repository root:
    .venv\\Scripts\\python courses\\electives\\01-generation\\27-image-editing\\impl\\run.py
"""

from __future__ import annotations  # 允许类型注解延迟求值
import time  # 用于统计运行耗时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 导入 mse_loss 等函数式算子
from core import (  # 从同目录 core.py 导入机制实现
    ConditionalDenoiser,  # 条件去噪器
    ControlBranch,  # 控制分支
    build_control_input,  # 拼接控制分支输入
    ddpm_sample,  # DDPM 采样器
    diffusion_terms,  # 由 betas 计算 alpha 系列
    linear_beta_schedule,  # 线性 beta 调度
    q_sample,  # 前向加噪
)  # 结束从 core 的导入


def nearest_center(samples: torch.Tensor, centers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 找每个样本最近的模式中心
    distances = torch.cdist(samples, centers)  # (N, K) 欧氏距离矩阵
    nearest = distances.argmin(dim=-1)  # (N,) 最近的模式下标
    return nearest, distances.min(dim=-1).values  # 返回最近类别与最近距离


def main() -> None:  # 主流程
    seed = 0  # 固定随机种子
    torch.manual_seed(seed)  # 固定 CPU 随机数
    if torch.cuda.is_available():  # 有 GPU 时也固定
        torch.cuda.manual_seed_all(seed)  # 固定 CUDA 随机数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    start = time.perf_counter()  # 记录实验开始时间

    num_classes = 4  # 四个高斯模式，也是四个类别
    centers = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], device=device)  # 四个模式中心
    mode_std = 0.15  # 每个模式的标准差
    num_steps = 50  # 扩散步数 T
    betas = linear_beta_schedule(num_steps).to(device)  # (T,) 的 beta 序列
    alphas, alpha_bar = diffusion_terms(betas)  # alphas 与 alpha_bar，形状都是 (T,)
    null_class = num_classes  # null 类的索引，用来表示“无类别”

    hidden = 128  # MLP 宽度
    time_dim = 32  # 时间编码维度
    class_dim = 16  # 类别编码维度
    model = ConditionalDenoiser(num_classes, hidden, time_dim, class_dim).to(device)  # 构建条件去噪器
    model_params = sum(p.numel() for p in model.parameters())  # 统计参数量
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # Adam 优化器

    batch_size = 256  # 训练 batch 大小
    train_steps = 1500  # 训练步数
    drop_prob = 0.1  # 类别 dropout 概率，用于训练无条件分支
    model.train()  # 切换到训练模式
    for step in range(train_steps):  # 逐步训练去噪器
        y = torch.randint(0, num_classes, (batch_size,), device=device)  # 随机采样类别
        x0 = centers[y] + mode_std * torch.randn(batch_size, 2, device=device)  # 从对应模式采样 x_0
        t = torch.randint(0, num_steps, (batch_size,), device=device)  # 随机时间步
        noise = torch.randn_like(x0)  # 目标噪声
        x_t = q_sample(x0, t, noise, alpha_bar)  # 加噪得到 x_t
        y_in = y.clone()  # 复制标签，避免修改原标签
        dropped = torch.rand(batch_size, device=device) < drop_prob  # 每步随机丢弃 10% 标签
        y_in[dropped] = null_class  # 被丢弃的样本改用 null 类
        eps = model(x_t, t, y_in)  # 预测噪声
        loss = F.mse_loss(eps, noise)  # epsilon 回归损失
        optimizer.zero_grad(set_to_none=True)  # 清空上一步梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        if step % 300 == 0 or step == train_steps - 1:  # 每 300 步打印一次
            print(f"step={step:04d} loss={loss.item():.4f}")  # 打印当前损失

    model.eval()  # 切换到评估模式
    print(f"device={device} seed={seed} params={model_params:,} num_steps={num_steps}")  # 打印环境与模型规模
    num_eval = 1000  # 每个类别采样 1000 个点
    scales = [0.0, 1.0, 2.0, 4.0]  # 不同 CFG 强度
    print("cfg_scale  acc    mean_target_dist  mode_counts")  # 打印表头
    for scale in scales:  # 遍历 CFG 强度
        correct = 0  # 命中目标类别的样本数
        total = 0  # 样本总数
        target_dists = []  # 每个类别到目标中心的平均距离
        mode_counts = torch.zeros(num_classes, dtype=torch.long)  # 四个模式的计数
        for c in range(num_classes):  # 遍历四个条件类别
            y = torch.full((num_eval,), c, dtype=torch.long, device=device)  # 条件标签
            samples = ddpm_sample(model, y, betas, alphas, alpha_bar, null_class, scale)  # 按该 CFG 强度采样
            nearest, _ = nearest_center(samples, centers)  # 最近模式
            correct += (nearest == c).sum().item()  # 统计命中目标
            total += num_eval  # 累加总数
            mode_counts += torch.bincount(nearest.cpu(), minlength=num_classes)  # 统计模式分布
            target_dists.append((samples - centers[c]).norm(dim=-1).mean().item())  # 到目标中心的平均距离
        acc = correct / total  # 条件命中率
        mean_dist = sum(target_dists) / len(target_dists)  # 平均距离
        print(f"{scale:8.1f}  {acc:.4f}  {mean_dist:.4f}  {mode_counts.tolist()}")  # 打印一行评估结果

    for p in model.parameters():  # 冻结已经训练好的去噪器
        p.requires_grad_(False)  # 关闭梯度
    eval_batch = 1024  # 固定评估 batch
    torch.manual_seed(123)  # 固定控制实验的评估数据
    y_eval = torch.randint(0, num_classes, (eval_batch,), device=device)  # 评估类别
    x0_eval = centers[y_eval] + mode_std * torch.randn(eval_batch, 2, device=device)  # 评估 x_0
    t_eval = torch.randint(0, num_steps, (eval_batch,), device=device)  # 评估时间步
    x_t_eval = q_sample(x0_eval, t_eval, torch.randn(eval_batch, 2, device=device), alpha_bar)  # 加噪得到 x_t
    with torch.no_grad():  # 底座冻结，只做前向
        eps_null_eval = model(x_t_eval, t_eval, torch.full_like(y_eval, null_class))  # 无条件预测
        eps_cond_eval = model(x_t_eval, t_eval, y_eval)  # 条件预测
    target_eval = eps_cond_eval - eps_null_eval  # 控制分支要拟合的残差
    control_eval = build_control_input(x_t_eval, t_eval, y_eval, num_classes, time_dim)  # 控制分支输入
    branch = ControlBranch(2 + time_dim + num_classes).to(device)  # 构建控制分支
    with torch.no_grad():  # 初始化时检查零卷积
        init_correction = branch(control_eval)  # 初始残差
    init_delta = init_correction.abs().max().item()  # 初始残差的最大绝对值
    base_mse = F.mse_loss(eps_null_eval, eps_cond_eval).item()  # 不加控制分支时的误差
    print(f"zero_conv_init_max_abs_correction={init_delta:.6f}")  # 应严格为 0
    print(f"control_before_mse={base_mse:.4f}")  # 训练前的误差

    branch_params = sum(p.numel() for p in branch.parameters())  # 控制分支参数量
    optimizer = torch.optim.Adam(branch.parameters(), lr=1e-3)  # 只优化控制分支
    branch.train()  # 控制分支进入训练模式
    control_steps = 300  # 控制分支训练步数
    control_batch = 256  # 控制分支 batch
    for step in range(control_steps):  # 训练控制分支
        y = torch.randint(0, num_classes, (control_batch,), device=device)  # 类别
        x0 = centers[y] + mode_std * torch.randn(control_batch, 2, device=device)  # x_0
        t = torch.randint(0, num_steps, (control_batch,), device=device)  # 时间步
        x_t = q_sample(x0, t, torch.randn(control_batch, 2, device=device), alpha_bar)  # 加噪得到 x_t
        with torch.no_grad():  # 底座不更新
            eps_null = model(x_t, t, torch.full_like(y, null_class))  # 无条件预测
            eps_cond = model(x_t, t, y)  # 条件预测
        control = build_control_input(x_t, t, y, num_classes, time_dim)  # 控制输入
        correction = branch(control)  # 分支预测的残差
        loss = F.mse_loss(eps_null + correction, eps_cond)  # 让底座加残差逼近条件预测
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新控制分支
        if step % 100 == 0 or step == control_steps - 1:  # 每 100 步打印
            print(f"control_step={step:04d} loss={loss.item():.4f}")  # 打印控制分支损失

    branch.eval()  # 控制分支进入评估模式
    with torch.no_grad():  # 在固定评估 batch 上比较
        final_correction = branch(control_eval)  # 最终残差
    after_mse = F.mse_loss(eps_null_eval + final_correction, eps_cond_eval).item()  # 训练后的误差
    weight_abs_sum = branch.zero_conv.conv.weight.abs().sum().item()  # 零卷积权重幅度
    print(f"control_branch_params={branch_params:,}")  # 控制分支参数量
    print(f"control_after_mse={after_mse:.4f}")  # 训练后的误差
    print(f"zero_conv_weight_abs_sum={weight_abs_sum:.4f}")  # 权重从 0 变为非零
    print(f"mse_reduction={1.0 - after_mse / base_mse:.4f}")  # 误差下降比例
    print(f"elapsed_sec={time.perf_counter() - start:.2f}")  # 总耗时


if __name__ == "__main__":  # 只有直接执行脚本时才运行
    main()  # 开始实验
