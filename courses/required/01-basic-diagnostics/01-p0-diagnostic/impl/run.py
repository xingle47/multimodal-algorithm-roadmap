from __future__ import annotations  # 延迟注解

import os  # 读取 CPU 数量
import sys  # 修改模块搜索路径
import time  # 计时
from pathlib import Path  # 处理脚本路径

import numpy as np  # bootstrap 模拟
import torch  # 张量

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 把当前 impl 目录加入搜索路径

from core import (  # 从本课 core.py 导入机制函数
    bf16_weight_gb,  # BF16 权重显存估算
    bootstrap_ci,  # bootstrap 置信区间
    bootstrap_coverage,  # 置信区间覆盖率
    cross_entropy,  # 交叉熵
    evaluate_logistic,  # 线性分类器评估
    fit_logistic,  # 线性分类器训练
    get_device,  # 设备选择
    kv_cache_bytes,  # KV cache 公式
    linear_forward_backward,  # 手写线性层反向传播
    make_toy_data,  # 合成数据
    set_seed,  # 固定种子
    softmax,  # softmax
    softmax_ce_grad,  # softmax+CE 闭式梯度
)  # 导入结束


def gradient_checks(device: torch.device) -> dict[str, float]:  # 检查 softmax、交叉熵与线性层梯度
    generator = torch.Generator().manual_seed(0)  # 固定随机数
    logits = torch.randn(8, 4, generator=generator, dtype=torch.float64).to(device)  # 随机 logits，形状 [8, 4]
    labels = torch.randint(0, 4, (8,), generator=generator).to(device)  # 随机标签，形状 [8]
    softmax_rows = softmax(logits)  # 计算 softmax
    row_sum_error = float((softmax_rows.sum(dim=-1) - 1.0).abs().max())  # 行和应接近 1
    logits_autograd = logits.clone().detach().requires_grad_(True)  # 需要梯度的副本
    loss_auto = cross_entropy(logits_autograd, labels)  # autograd 版本损失
    loss_auto.backward()  # 求梯度
    analytic = softmax_ce_grad(logits, labels)  # 手写闭式梯度
    grad_error = float((analytic - logits_autograd.grad).abs().max())  # 两者最大误差
    x = torch.randn(8, 3, generator=generator, dtype=torch.float64).to(device)  # 输入，形状 [8, 3]
    weight = torch.randn(4, 3, generator=generator, dtype=torch.float64).to(device).requires_grad_(True)  # 权重，形状 [4, 3]
    bias = torch.randn(4, generator=generator, dtype=torch.float64).to(device).requires_grad_(True)  # 偏置，形状 [4]
    manual_loss, manual_gw, manual_gb = linear_forward_backward(x, weight, bias, labels)  # 手写前向和反向
    auto_loss = cross_entropy(x @ weight.t() + bias, labels)  # autograd 前向
    auto_loss.backward()  # autograd 反向
    loss_error = abs(float(manual_loss.detach()) - float(auto_loss.detach()))  # 损失误差
    weight_error = float((manual_gw - weight.grad).abs().max())  # dW 误差
    bias_error = float((manual_gb - bias.grad).abs().max())  # db 误差
    return {  # 返回所有检查指标
        "softmax_row_sum_max_err": row_sum_error,  # softmax 归一化误差
        "softmax_ce_grad_max_err": grad_error,  # (p-y)/N 梯度误差
        "linear_loss_abs_err": loss_error,  # 损失误差
        "linear_dw_max_err": weight_error,  # dW 误差
        "linear_db_max_err": bias_error,  # db 误差
    }  # 返回字典结束


def learning_rate_checks(device: torch.device) -> dict[str, dict[str, float]]:  # 对比不同学习率的训练行为
    x_train, y_train = make_toy_data(128, seed=1, device=device)  # 训练集
    x_val, y_val = make_toy_data(512, seed=2, device=device)  # 独立验证集
    results: dict[str, dict[str, float]] = {}  # 保存每种学习率的结果
    for lr in (0.1, 1e-4, 1000.0):  # 正常、过小、过大三种学习率
        weight, bias, losses, diverged_at = fit_logistic(x_train, y_train, steps=300, lr=lr, seed=0)  # 训练
        train_loss = evaluate_logistic(x_train, y_train, weight, bias)  # 训练损失
        val_loss = evaluate_logistic(x_val, y_val, weight, bias)  # 验证损失
        label = f"lr_{lr:g}"  # 结果键名
        results[label] = {  # 记录该学习率的摘要
            "first_loss": losses[0],  # 初始损失
            "best_loss": min(losses),  # 训练过程中最低损失
            "last_loss": losses[-1],  # 最后一步损失
            "val_loss": val_loss,  # 验证损失
            "train_loss": train_loss,  # 训练损失
            "diverged_at": float(diverged_at),  # 首次发散步，-1 表示未发散
        }  # 记录结束
    baseline = results["lr_0.1"]  # 使用正常学习率作为泄漏对照
    leaked_x = torch.cat([x_train[:32], x_val[:32]], dim=0)  # 让验证集混入一半训练样本
    leaked_y = torch.cat([y_train[:32], y_val[:32]], dim=0)  # 对应标签
    weight0, bias0, _, _ = fit_logistic(x_train, y_train, steps=300, lr=0.1, seed=0)  # 重新训练正常模型
    clean_val = evaluate_logistic(x_val, y_val, weight0, bias0)  # 干净验证损失
    leaked_val = evaluate_logistic(leaked_x, leaked_y, weight0, bias0)  # 混入训练样本后的验证损失
    baseline["clean_val_loss"] = clean_val  # 记录干净验证损失
    baseline["leaked_val_loss"] = leaked_val  # 记录泄漏验证损失
    baseline["leakage_gap"] = leaked_val - clean_val  # 负值表示泄漏让验证损失虚低
    return results  # 返回所有学习率结果


def bootstrap_checks() -> dict[str, float]:  # 检查 bootstrap 区间与覆盖率
    generator = np.random.default_rng(3)  # 固定数据种子
    sample = generator.standard_normal(50) + 1.0  # 均值 1.0 的 50 个样本
    low, high, mean = bootstrap_ci(sample, n_boot=2000, seed=0)  # 95% percentile 区间
    small = generator.standard_normal(20) + 1.0  # 小样本
    large = generator.standard_normal(200) + 1.0  # 大样本
    small_low, small_high, _ = bootstrap_ci(small, n_boot=1000, seed=1)  # 小样本区间
    large_low, large_high, _ = bootstrap_ci(large, n_boot=1000, seed=2)  # 大样本区间
    coverage = bootstrap_coverage(n=40, reps=200, seed=0, n_boot=400)  # 模拟覆盖率
    return {  # 返回指标
        "mean": mean,  # 样本均值
        "ci_low": low,  # 区间下界
        "ci_high": high,  # 区间上界
        "mean_inside_ci": float(low <= mean <= high),  # 样本均值是否在区间内
        "width_n20": small_high - small_low,  # n=20 的区间宽度
        "width_n200": large_high - large_low,  # n=200 的区间宽度
        "coverage": coverage,  # 名义 95% 覆盖率的经验估计
    }  # 返回字典结束


def main() -> int:  # 主实验
    torch.set_num_threads(min(4, os.cpu_count() or 1))  # 控制线程数，避免计时抖动
    device = get_device()  # 选择设备
    set_seed(0)  # 固定全局种子
    start = time.perf_counter()  # 开始计时
    print(f"device={device} torch={torch.__version__} seed=0")  # 打印环境
    checks = gradient_checks(device)  # 运行梯度检查
    for key, value in checks.items():  # 打印每项误差
        print(f"gradcheck_{key}={value:.3e}")  # 科学计数法输出
    lr_results = learning_rate_checks(device)  # 运行学习率对照
    for label, metrics in lr_results.items():  # 打印每种学习率指标
        print(  # 拼接单行输出
            f"{label} first={metrics['first_loss']:.4f} best={metrics['best_loss']:.4f} "  # 初始与最低损失
            f"last={metrics['last_loss']:.4f} train={metrics['train_loss']:.4f} "  # 最后与训练损失
            f"val={metrics['val_loss']:.4f} diverged_at={metrics['diverged_at']:.0f}"  # 验证损失与发散步
        )  # 输出结束
    baseline = lr_results["lr_0.1"]  # 正常学习率的结果
    print(  # 打印数据泄漏演示
        f"leakage clean_val={baseline['clean_val_loss']:.4f} "  # 干净验证损失
        f"leaked_val={baseline['leaked_val_loss']:.4f} gap={baseline['leakage_gap']:.4f}"  # 泄漏后损失与差值
    )  # 输出结束
    boot = bootstrap_checks()  # 运行 bootstrap
    for key, value in boot.items():  # 打印 bootstrap 指标
        print(f"bootstrap_{key}={value:.4f}")  # 四位小数输出
    print(f"memory_7b_bf16_weights_gb={bf16_weight_gb(7_000_000_000):.2f}")  # 7B BF16 权重大小
    print(f"memory_llama7b_kv_4k_gib={kv_cache_bytes(32, 32, 128, 1, 4096) / 2**30:.3f}")  # LLaMA-7B 4k KV cache
    print(f"memory_llama7b_kv_8k_gib={kv_cache_bytes(32, 32, 128, 1, 8192) / 2**30:.3f}")  # LLaMA-7B 8k KV cache
    print(f"elapsed_sec={time.perf_counter() - start:.3f}")  # 总耗时
    return 0  # 正常退出


if __name__ == "__main__":  # 直接运行脚本时
    raise SystemExit(main())  # 用返回值作为退出码
