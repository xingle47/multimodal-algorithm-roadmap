"""训练 2D 条件 epsilon 网络，比较 DDPM/DDIM/CFG 采样（合成双月）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 均方误差

from core import (  # 导入本目录实现
    EpsNet,  # 条件噪声网络
    NULL_LABEL,  # 空条件标签
    ddpm_sample,  # DDPM 采样器
    ddim_sample,  # DDIM 采样器
    linear_beta_schedule,  # beta 调度
    make_two_moons,  # 合成双月数据
    nearest_neighbor_metrics,  # 采样质量指标
    q_sample,  # 前向加噪
    total_params,  # 参数量
)  # 结束导入


def evaluate_sampler(name: str, sampler, model, labels, real_x, real_y, seed: int = 1234) -> None:  # 采样并打印指标
    generator = torch.Generator(device=labels.device).manual_seed(seed)  # 固定采样噪声
    start = time.perf_counter()  # 开始计时
    samples = sampler(generator)  # 生成样本
    elapsed = time.perf_counter() - start  # 采样耗时
    metrics = nearest_neighbor_metrics(samples.cpu(), labels.cpu(), real_x.cpu(), real_y.cpu())  # 计算指标
    print(  # 打印一行结果
        f"sampler={name} time={elapsed:.3f}s nn_dist={metrics['nn_dist']:.4f} "  # 名称与耗时
        f"class_match={metrics['class_match']:.4f} coverage={metrics['coverage']:.4f} "  # 条件一致率与覆盖率
        f"nn0={metrics['nn_dist_class0']:.4f} nn1={metrics['nn_dist_class1']:.4f}"  # 分两类的距离
    )  # 结束打印


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device}")  # 打印设备
    num_steps = 200  # 扩散总步数
    betas, alphas, alphas_cumprod = linear_beta_schedule(num_steps)  # 线性 beta 调度
    betas = betas.to(device)  # 移到设备
    alphas = alphas.to(device)  # 移到设备
    alphas_cumprod = alphas_cumprod.to(device)  # 移到设备
    x_all, y_all = make_two_moons(4096, noise=0.08)  # 合成训练数据
    x_all = x_all.to(device)  # 移到设备
    y_all = y_all.to(device)  # 移到设备
    print(f"data x={tuple(x_all.shape)} y={tuple(y_all.shape)} num_steps={num_steps}")  # 打印数据形状

    model = EpsNet(hidden=128, time_dim=32).to(device)  # 条件 epsilon 网络
    print(f"params={total_params(model)}")  # 打印参数量
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)  # Adam 优化器
    batch_size = 256  # batch 大小
    train_steps = 1500  # 训练步数
    loss_history = []  # 记录 loss 以回看趋势

    model.train()  # 训练模式
    for step in range(train_steps):  # 训练循环
        index = torch.randint(0, x_all.size(0), (batch_size,), device=device)  # 随机 batch 下标
        x0 = x_all[index]  # 干净数据 (B,2)
        labels = y_all[index].clone()  # 条件标签 (B,)
        t = torch.randint(0, num_steps, (batch_size,), device=device)  # 随机时间步 (B,)
        noise = torch.randn_like(x0)  # 真实噪声 (B,2)
        x_t = q_sample(x0, t, noise, alphas_cumprod)  # 加噪样本 (B,2)
        drop_mask = torch.rand(batch_size, device=device) < 0.1  # 10% 标签丢弃用于 CFG
        labels = torch.where(drop_mask, torch.full_like(labels, NULL_LABEL), labels)  # 丢弃的标签改为 NULL
        predicted = model(x_t, t, labels)  # 预测噪声 (B,2)
        loss = F.mse_loss(predicted, noise)  # epsilon 回归损失
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        loss_history.append(loss.item())  # 记录
        if step % 300 == 0 or step == train_steps - 1:  # 定期打印
            print(f"step={step:04d} loss={loss.item():.4f}")  # 打印训练 loss
    print(f"train_loss_last100={sum(loss_history[-100:]) / 100:.4f}")  # 最后 100 步平均

    model.eval()  # 切到评估模式
    per_class = 256  # 每类采样数
    labels_eval = torch.cat(  # 构造评估条件标签
        [torch.zeros(per_class, dtype=torch.long), torch.ones(per_class, dtype=torch.long)]  # 两类各 256 个
    ).to(device)  # 移到设备

    evaluate_sampler(  # DDPM 基线
        "DDPM-200-w1.0",  # 名称
        lambda generator: ddpm_sample(model, labels_eval, betas, alphas, alphas_cumprod, 1.0, generator),  # DDPM
        model, labels_eval, x_all, y_all,  # 模型与数据
    )  # 结束 DDPM 评估
    for steps in (50, 20, 10, 5):  # 比较不同 DDIM 步数
        evaluate_sampler(  # DDIM 评估
            f"DDIM-{steps}-w1.0",  # 名称
            lambda generator, steps=steps: ddim_sample(model, labels_eval, alphas_cumprod, steps, 1.0, generator),  # DDIM
            model, labels_eval, x_all, y_all,  # 模型与数据
        )  # 结束 DDIM 评估
    for guidance in (0.0, 2.0, 4.0):  # 比较 CFG 权重
        evaluate_sampler(  # CFG 评估
            f"DDIM-50-w{guidance:.1f}",  # 名称
            lambda generator, guidance=guidance: ddim_sample(model, labels_eval, alphas_cumprod, 50, guidance, generator),  # DDIM+CFG
            model, labels_eval, x_all, y_all,  # 模型与数据
        )  # 结束 CFG 评估


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
