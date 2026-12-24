# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""优化器机制实验：从零实现 SGD-Momentum、Adam、AdamW 与 Adafactor 的更新。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import torch  # 张量与自动微分
from torch import nn  # 神经网络模块


class BaseOptimizer:  # 手写优化器基类
    """只保存参数列表与学习率，更新公式由子类实现。"""  # 类说明

    def __init__(self, params, lr: float) -> None:  # 构造函数
        self.params = list(params)  # 参数引用
        self.lr = lr  # 学习率

    def zero_grad(self) -> None:  # 清空梯度
        """把所有参数的梯度置空。"""  # 函数说明
        for param in self.params:  # 遍历参数
            param.grad = None  # 释放梯度张量

    def step(self) -> None:  # 更新参数
        """由子类实现具体更新。"""  # 函数说明
        raise NotImplementedError  # 基类不提供实现


class SGDMomentum(BaseOptimizer):  # SGD + 动量
    """buf = momentum * buf + g；p = p - lr * buf。"""  # 类说明

    def __init__(self, params, lr: float = 0.05, momentum: float = 0.9) -> None:  # 构造函数
        super().__init__(params, lr)  # 保存参数与学习率
        self.momentum = momentum  # 动量系数
        self.buffers = [torch.zeros_like(p) for p in self.params]  # 每个参数的动量缓冲
        self.t = 0  # 步数计数

    def step(self) -> None:  # 一次更新
        """执行带动量的 SGD 更新。"""  # 函数说明
        self.t += 1  # 记录步数
        with torch.no_grad():  # 手动更新不追踪梯度
            for param, buffer in zip(self.params, self.buffers):  # 遍历参数与缓冲
                if param.grad is None:  # 没有梯度的参数跳过
                    continue  # 下一个参数
                buffer.mul_(self.momentum).add_(param.grad)  # 累积动量
                param.add_(buffer, alpha=-self.lr)  # 沿动量方向更新


class Adam(BaseOptimizer):  # Adam，支持耦合 L2
    """m/v 一阶二阶矩 + bias correction；weight_decay 以 g += wd*p 方式实现 L2。"""  # 类说明

    def __init__(self, params, lr: float = 2e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0) -> None:  # 构造函数
        super().__init__(params, lr)  # 保存参数与学习率
        self.beta1, self.beta2 = betas  # 两个衰减系数
        self.eps = eps  # 数值稳定项
        self.weight_decay = weight_decay  # 权重衰减系数
        self.decoupled = False  # 默认 L2 耦合到梯度
        self.m = [torch.zeros_like(p) for p in self.params]  # 一阶矩
        self.v = [torch.zeros_like(p) for p in self.params]  # 二阶矩
        self.t = 0  # 步数计数

    def step(self) -> None:  # 一次更新
        """执行 Adam / AdamW 更新，decoupled 决定权重衰减位置。"""  # 函数说明
        self.t += 1  # 全局步数
        with torch.no_grad():  # 手动更新不追踪梯度
            for i, param in enumerate(self.params):  # 遍历参数
                if param.grad is None:  # 没有梯度则跳过
                    continue  # 下一个参数
                grad = param.grad  # 当前梯度
                if self.weight_decay > 0 and not self.decoupled:  # 耦合 L2
                    grad = grad + self.weight_decay * param  # 把 L2 项加进梯度
                m = self.m[i]  # 一阶矩状态
                v = self.v[i]  # 二阶矩状态
                m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)  # m = b1 m + (1-b1) g
                v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)  # v = b2 v + (1-b2) g^2
                m_hat = m / (1.0 - self.beta1 ** self.t)  # 一阶矩偏差修正
                v_hat = v / (1.0 - self.beta2 ** self.t)  # 二阶矩偏差修正
                if self.weight_decay > 0 and self.decoupled:  # 解耦权重衰减
                    param.mul_(1.0 - self.lr * self.weight_decay)  # 直接收缩参数
                param.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)  # 参数更新


class AdamW(Adam):  # AdamW
    """与 Adam 相同的矩估计，但权重衰减直接乘在参数上（解耦）。"""  # 类说明

    def __init__(self, params, lr: float = 2e-3, betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.1) -> None:  # 构造函数
        super().__init__(params, lr, betas, eps, weight_decay)  # 复用 Adam 状态
        self.decoupled = True  # 打开解耦权重衰减


class Adafactor(BaseOptimizer):  # Adafactor
    """二阶矩用行列均值分解（2D 参数）或完整向量（1D），并裁剪更新 RMS。"""  # 类说明

    def __init__(self, params, lr: float = 2e-3, beta2: float = 0.999, eps: float = 1e-30, weight_decay: float = 0.0) -> None:  # 构造函数
        super().__init__(params, lr)  # 保存参数与学习率
        self.beta2 = beta2  # 二阶矩衰减
        self.eps = eps  # 防止除零
        self.weight_decay = weight_decay  # 解耦权重衰减
        self.t = 0  # 步数计数
        self.v_row = [None] * len(self.params)  # 行方向二阶矩
        self.v_col = [None] * len(self.params)  # 列方向二阶矩
        self.v_full = [None] * len(self.params)  # 1D 参数的完整二阶矩

    def step(self) -> None:  # 一次更新
        """执行 Adafactor 更新并裁剪更新 RMS 到 1。"""  # 函数说明
        self.t += 1  # 全局步数
        beta2_t = 1.0 - self.t ** (-0.8)  # 逐步增大的衰减
        with torch.no_grad():  # 手动更新不追踪梯度
            for i, param in enumerate(self.params):  # 遍历参数
                if param.grad is None:  # 没有梯度则跳过
                    continue  # 下一个参数
                grad = param.grad  # 当前梯度
                grad_sq = grad * grad + self.eps  # 平方梯度
                if param.dim() >= 2:  # 2D 参数用分解状态
                    row = grad_sq.mean(dim=-1, keepdim=True)  # 每行均值
                    col = grad_sq.mean(dim=0)  # 每列均值
                    if self.v_row[i] is None:  # 首次见到该参数
                        self.v_row[i] = torch.zeros_like(row)  # 初始化行状态
                        self.v_col[i] = torch.zeros_like(col)  # 初始化列状态
                    self.v_row[i] = beta2_t * self.v_row[i] + (1.0 - beta2_t) * row  # 更新行状态
                    self.v_col[i] = beta2_t * self.v_col[i] + (1.0 - beta2_t) * col  # 更新列状态
                    v = self.v_row[i] * self.v_col[i] / self.v_row[i].mean().clamp_min(self.eps)  # 重建完整二阶矩
                else:  # 1D 参数保留完整状态
                    if self.v_full[i] is None:  # 首次见到该参数
                        self.v_full[i] = torch.zeros_like(grad)  # 初始化完整状态
                    self.v_full[i] = beta2_t * self.v_full[i] + (1.0 - beta2_t) * grad_sq  # 更新完整状态
                    v = self.v_full[i]  # 使用完整状态
                update = grad / v.sqrt()  # 自适应步长
                rms = update.pow(2).mean().sqrt()  # 更新的均方根
                if rms > 1.0:  # 更新过大时裁剪
                    update = update / rms  # 缩放到 RMS=1
                if self.weight_decay > 0:  # 解耦权重衰减
                    param.mul_(1.0 - self.lr * self.weight_decay)  # 收缩参数
                param.add_(update, alpha=-self.lr)  # 沿更新方向下降


def optimizer_state_bytes(name: str, model: nn.Module) -> int:  # 估算优化器状态字节
    """按算法估算 fp32 优化器状态张量的字节数（不含参数与梯度）。"""  # 函数说明
    total = 0  # 累计字节
    for param in model.parameters():  # 遍历参数
        if name in ("adam", "adamw"):  # Adam 系保存 m 与 v
            total += 2 * param.numel() * 4  # 两份 fp32 状态
        elif name == "sgd":  # SGD 动量一份状态
            total += param.numel() * 4  # 一份 fp32 动量
        elif name == "adafactor":  # Adafactor 分解状态
            if param.dim() >= 2:  # 2D 参数
                total += (param.shape[0] + param.shape[1]) * 4  # 行 + 列
            else:  # 1D 参数
                total += param.numel() * 4  # 完整状态
        else:  # 未知优化器
            raise ValueError(name)  # 明确报错
    return total  # 返回总字节数


class CausalLM(nn.Module):  # 小型字符级语言模型
    """词嵌入 + 位置嵌入 + Pre-LN TransformerEncoder + 共享 lm_head。"""  # 类说明

    def __init__(self, vocab_size: int, dim: int = 64, n_heads: int = 4, n_layers: int = 2, max_len: int = 32, ffn: int = 128) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.max_len = max_len  # 最大上下文长度
        self.token_embed = nn.Embedding(vocab_size, dim)  # 输入词嵌入
        self.pos_embed = nn.Embedding(max_len, dim)  # 位置嵌入
        nn.init.normal_(self.token_embed.weight, std=0.02)  # 小初始化
        nn.init.normal_(self.pos_embed.weight, std=0.02)  # 小初始化
        layer = nn.TransformerEncoderLayer(  # 单个标准层
            d_model=dim,  # 隐藏维度
            nhead=n_heads,  # 头数
            dim_feedforward=ffn,  # FFN 宽度
            dropout=0.0,  # 取消 dropout 便于复现
            activation="gelu",  # GELU 激活
            batch_first=True,  # 输入形状 (B,T,C)
            norm_first=True,  # Pre-LN
        )  # 结束单层
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)  # 堆叠层
        self.norm = nn.LayerNorm(dim)  # 最终归一化
        self.head = nn.Linear(dim, vocab_size, bias=False)  # 输出词表 logits
        self.head.weight = self.token_embed.weight  # 共享输入输出嵌入

    def forward(self, idx: torch.Tensor) -> torch.Tensor:  # 前向
        seq_len = idx.shape[1]  # 序列长度
        positions = torch.arange(seq_len, device=idx.device)  # 位置下标
        x = self.token_embed(idx) + self.pos_embed(positions)  # (B,T,C)
        mask = torch.triu(  # 严格上三角为 True
            torch.ones(seq_len, seq_len, device=idx.device, dtype=torch.bool),  # 全 1 矩阵
            diagonal=1,  # 屏蔽未来位置
        )  # 因果 mask
        x = self.encoder(x, mask=mask)  # 标准 Transformer 编码器
        x = self.norm(x)  # 输出归一化
        return self.head(x)  # (B,T,V)


def total_params(model: nn.Module) -> int:  # 统计参数量
    """返回模型参数总量。"""  # 函数说明
    return sum(p.numel() for p in model.parameters())  # 累加参数
