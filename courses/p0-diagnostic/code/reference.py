# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
from __future__ import annotations  # 允许延迟解析类型注解

import math  # 提供 isfinite 等数学工具
import os  # 读取环境变量中的设备选择

import numpy as np  # 数值数组，用于 bootstrap
import torch  # 张量与自动微分

# P0 基础诊断的最小机制实现：softmax、交叉熵、手写线性层反向传播、训练循环与 bootstrap。
# 全部实现刻意保持短小，便于逐行对照公式；它不是生产库代码。


def get_device() -> torch.device:  # 选择运行设备，CPU 必须可用
    forced = os.environ.get("LAB_DEVICE", "").strip().lower()  # 读取可选的强制设备
    if forced:  # 如果用户显式指定
        return torch.device(forced)  # 直接使用指定设备
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 有 GPU 就自动切换


def set_seed(seed: int) -> None:  # 固定随机种子，保证可复现
    np.random.seed(seed)  # 固定 numpy 种子
    torch.manual_seed(seed)  # 固定 torch CPU 种子
    if torch.cuda.is_available():  # 如果存在 CUDA 设备
        torch.cuda.manual_seed_all(seed)  # 固定所有 CUDA 设备种子


def softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:  # 数值稳定的 softmax
    shifted = logits - logits.max(dim=dim, keepdim=True).values  # 减最大值，避免 exp 溢出
    exp = shifted.exp()  # 逐元素指数
    return exp / exp.sum(dim=dim, keepdim=True)  # 按指定维度归一化


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:  # 多分类交叉熵
    log_probs = torch.log_softmax(logits, dim=-1)  # 先取 log-softmax，数值稳定
    return torch.nn.functional.nll_loss(log_probs, targets)  # 负对数似然取平均


def softmax_ce_grad(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:  # 闭式梯度 (p - y) / N
    probs = softmax(logits)  # 每个样本的预测概率
    one_hot = torch.nn.functional.one_hot(targets, num_classes=logits.shape[-1]).to(logits.dtype)  # 标签 one-hot
    return (probs - one_hot) / logits.shape[0]  # 对 batch 取平均后的梯度


def linear_forward_backward(  # 手写线性层 + softmax 交叉熵的前向与反向
    x: torch.Tensor,  # 输入，形状 [N, D]
    weight: torch.Tensor,  # 权重，形状 [C, D]
    bias: torch.Tensor,  # 偏置，形状 [C]
    targets: torch.Tensor,  # 类别编号，形状 [N]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回 loss、dW、db
    logits = x @ weight.t() + bias  # 前向：logits = x W^T + b，形状 [N, C]
    loss = cross_entropy(logits, targets)  # 交叉熵损失
    grad_logits = softmax_ce_grad(logits, targets)  # softmax + CE 对 logits 的闭式梯度
    grad_weight = grad_logits.t() @ x  # 对 W 的梯度，形状 [C, D]
    grad_bias = grad_logits.sum(dim=0)  # 对 b 的梯度，形状 [C]
    return loss, grad_weight, grad_bias  # 返回三件套


def make_toy_data(n: int, seed: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:  # 生成二维二分类合成数据
    generator = torch.Generator().manual_seed(seed)  # 独立随机数生成器，保证数据固定
    x = torch.randn(n, 2, generator=generator)  # 二维高斯特征
    noise = torch.randn(n, generator=generator)  # 标签噪声
    margin = 1.5 * x[:, 0] - 2.0 * x[:, 1] + 0.2 * noise  # 线性决策边界加噪声
    y = (margin > 0).long()  # 大于零记为正类
    return x.to(device), y.to(device)  # 放到目标设备


def fit_logistic(  # 用全批量梯度下降训练一个线性二分类器
    x: torch.Tensor,  # 特征，形状 [N, 2]
    y: torch.Tensor,  # 标签，形状 [N]
    steps: int,  # 训练步数
    lr: float,  # 学习率
    seed: int,  # 权重初始化种子
) -> tuple[torch.Tensor, torch.Tensor, list[float], int]:  # 返回 w、b、loss 轨迹、发散步
    generator = torch.Generator().manual_seed(seed)  # 初始化用生成器
    weight = (torch.randn(2, 1, generator=generator) * 0.01).to(x.device).requires_grad_(True)  # 初始化权重
    bias = torch.zeros(1, device=x.device, requires_grad=True)  # 初始化偏置
    losses: list[float] = []  # 记录每步损失
    diverged_at = -1  # 发散步编号，-1 表示未发散
    for step in range(steps):  # 逐步更新
        score = x @ weight + bias  # 线性分数，形状 [N, 1]
        logits = torch.cat([torch.zeros_like(score), score], dim=1)  # 转成二分类 logits，形状 [N, 2]
        loss = cross_entropy(logits, y)  # 当前二分类交叉熵损失
        value = float(loss.detach())  # 转成浮点数便于记录
        if not math.isfinite(value) or value > 1e6:  # 检查数值是否爆炸
            diverged_at = step  # 记录首次发散步
            losses.append(float("inf"))  # 用无穷大标记该步
            break  # 发散后停止训练
        losses.append(value)  # 记录正常损失
        loss.backward()  # 反向传播得到梯度
        with torch.no_grad():  # 手动更新参数时关闭梯度追踪
            weight -= lr * weight.grad  # 更新权重
            bias -= lr * bias.grad  # 更新偏置
            weight.grad.zero_()  # 清零权重梯度
            bias.grad.zero_()  # 清零偏置梯度
    return weight.detach(), bias.detach(), losses, diverged_at  # 返回可复用的结果


def evaluate_logistic(  # 在给定数据集上评估线性分类器
    x: torch.Tensor,  # 特征
    y: torch.Tensor,  # 标签
    weight: torch.Tensor,  # 权重
    bias: torch.Tensor,  # 偏置
) -> float:  # 返回平均交叉熵损失
    with torch.no_grad():  # 评估不需要梯度
        score = x @ weight + bias  # 线性分数，形状 [N, 1]
        logits = torch.cat([torch.zeros_like(score), score], dim=1)  # 转成二分类 logits，形状 [N, 2]
        return float(cross_entropy(logits, y))  # 返回标量损失


def bootstrap_ci(  # 对样本均值做 percentile bootstrap 置信区间
    values: np.ndarray,   # 一维样本
    n_boot: int = 2000,  # bootstrap 重采样次数
    seed: int = 0,  # 固定重采样种子
    alpha: float = 0.05,  # 置信水平，默认 95%
) -> tuple[float, float, float]:  # 返回下界、上界、样本均值
    array = np.asarray(values, dtype=np.float64)  # 保证是浮点数组
    generator = np.random.default_rng(seed)  # numpy 随机数生成器
    indices = generator.integers(0, array.size, size=(n_boot, array.size))  # 有放回抽样索引
    means = array[indices].mean(axis=1)  # 每次重采样的均值
    low = float(np.quantile(means, alpha / 2.0))  # 左分位点
    high = float(np.quantile(means, 1.0 - alpha / 2.0))  # 右分位点
    return low, high, float(array.mean())  # 返回区间和点估计


def bootstrap_coverage(  # 用重复模拟检查置信区间的经验覆盖率
    n: int = 40,  # 每次样本量
    reps: int = 200,  # 重复实验次数
    seed: int = 0,  # 固定随机种子
    n_boot: int = 400,  # 每次 bootstrap 次数
) -> float:  # 返回覆盖率
    generator = np.random.default_rng(seed)  # 生成模拟数据
    hits = 0  # 命中次数
    for rep in range(reps):  # 重复多次独立实验
        sample = generator.standard_normal(n) + 1.0  # 真实均值为 1.0
        low, high, _ = bootstrap_ci(sample, n_boot=n_boot, seed=seed + rep)  # 计算本次区间
        if low <= 1.0 <= high:  # 检查真实均值是否落在区间内
            hits += 1  # 命中计数
    return hits / reps  # 返回经验覆盖率


def bf16_weight_gb(n_params: int) -> float:  # 估算 BF16 权重显存（GB）
    return n_params * 2 / 1e9  # 每个参数 2 字节


def kv_cache_bytes(  # KV cache 字节数公式
    n_layers: int,  # Transformer 层数
    n_kv_heads: int,  # 每层 KV 头数
    head_dim: int,  # 每个头的维度
    batch: int,  # batch 大小
    seq_len: int,  # 序列长度
    dtype_bytes: int = 2,  # 默认 BF16，每元素 2 字节
) -> int:  # 返回字节数
    return 2 * n_layers * n_kv_heads * head_dim * batch * seq_len * dtype_bytes  # K 和 V 两份
