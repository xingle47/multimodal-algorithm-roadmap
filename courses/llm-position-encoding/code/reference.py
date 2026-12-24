# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""位置编码机制实验：Sinusoidal、Learned、Relative Bias、RoPE、ALiBi 与 NoPE。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import math  # 注意力缩放用平方根

import torch  # 张量与自动微分
from torch import nn  # 神经网络模块


def build_rope(seq_len: int, head_dim: int, base: float = 10000.0, scale: float = 1.0, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # 构造 RoPE 的 cos/sin
    """按位置 i/scale 与几何频率生成 (seq_len, head_dim) 的旋转 cos/sin。"""  # 函数说明
    positions = torch.arange(seq_len, dtype=torch.float32, device=device) / scale  # 位置可被位置插值缩放
    dimensions = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)  # 只取偶数维
    inv_freq = 1.0 / (base ** (dimensions / head_dim))  # 几何衰减的频率
    angles = positions[:, None] * inv_freq[None, :]  # (T, D/2)
    table = torch.cat([angles, angles], dim=-1)  # 前后两半角度相同
    return table.cos(), table.sin()  # 返回 (T,D) 的 cos 与 sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:  # 旋转半维
    """把最后一维前后两半互换并给前半取负，构成 RoPE 的 90 度旋转。"""  # 函数说明
    first, second = x.chunk(2, dim=-1)  # 后半维要取负
    return torch.cat([-second, first], dim=-1)  # 拼接成旋转结果


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:  # 应用旋转
    """对 q/k 施加旋转：x * cos + rotate_half(x) * sin。"""  # 函数说明
    return x * cos + rotate_half(x) * sin  # cos/sin 会广播到 batch 与 head 维


def rope_unit_tests(device: torch.device | None = None, dim: int = 16, seq_len: int = 64) -> dict[str, bool]:  # RoPE 单元测试
    """检查旋转保范数、相对位置内积不变性与频率缩放。"""  # 函数说明
    torch.manual_seed(0)  # 固定测试数据
    q = torch.randn(1, 1, seq_len, dim, device=device)  # 随机 query
    k = torch.randn(1, 1, seq_len, dim, device=device)  # 随机 key
    cos, sin = build_rope(seq_len, dim, device=device)  # 基准旋转表
    cos = cos[None, None]  # (1,1,T,D)
    sin = sin[None, None]  # (1,1,T,D)
    q_rot = apply_rope(q, cos, sin)  # 旋转后的 query
    k_rot = apply_rope(k, cos, sin)  # 旋转后的 key
    norm_ok = bool(torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5))  # 旋转满足保范数
    double_ok = bool(torch.allclose(rotate_half(rotate_half(q)), -q, atol=1e-6))  # 旋转两次等于取负
    relative_ok = True  # 相对位置内积只依赖位移
    q_fixed = q[0, 0, 0]  # 固定在位置 0 的同一个 query 向量
    k_fixed = k[0, 0, 0]  # 固定在位置 0 的同一个 key 向量
    for delta in (1, 7, 19, 45):  # 测试多个相对位移
        values = []  # 同一对 q/k 在不同绝对位置的内积
        for anchor in range(0, seq_len - delta, 8):  # 改变绝对位置锚点
            q_m = apply_rope(q_fixed, cos[0, 0, anchor], sin[0, 0, anchor])  # 把 q 旋转到锚点
            k_n = apply_rope(k_fixed, cos[0, 0, anchor + delta], sin[0, 0, anchor + delta])  # 把 k 旋转到锚点+delta
            values.append(float((q_m * k_n).sum()))  # 记录该绝对位置下的内积
        spread = max(values) - min(values)  # 绝对位置带来的波动
        if spread > 1e-4:  # 理论上应与绝对位置无关
            relative_ok = False  # 标记失败
    cos2, sin2 = build_rope(seq_len * 2, dim, scale=2.0, device=device)  # 位置插值 scale=2
    scale_ok = bool(torch.allclose(cos2[0::2], cos[0, 0], atol=1e-6))  # 偶数位置应回到原角度
    scale_ok = scale_ok and bool(torch.allclose(sin2[0::2], sin[0, 0], atol=1e-6))  # sin 也要一致
    return {"norm_preserved": norm_ok, "rotate_twice_negates": double_ok, "relative_invariant": relative_ok, "frequency_scaling": scale_ok}  # 返回测试结果


class SinusoidalPosition(nn.Module):  # 正弦绝对位置编码
    """固定 sin/cos 表，任意长度可外推；乘一个小缩放与词嵌入量级匹配。"""  # 类说明

    def __init__(self, dim: int, scale: float = 0.1) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.scale = scale  # 位置编码幅度
        dimensions = torch.arange(0, dim, 2, dtype=torch.float32)  # 偶数维
        inv_freq = 1.0 / (10000.0 ** (dimensions / dim))  # 固定频率
        self.register_buffer("inv_freq", inv_freq, persistent=False)  # 不存入 state_dict

    def forward(self, positions: torch.Tensor) -> torch.Tensor:  # 前向
        angles = positions.float()[:, None] * self.inv_freq[None, :]  # (T,D/2)
        table = torch.cat([angles.sin(), angles.cos()], dim=-1)  # 正弦在前余弦在后
        return self.scale * table  # 返回 (T,D)


class LearnedPosition(nn.Module):  # 可学习绝对位置编码
    """训练长度内的可学习表；超出训练长度的位置填零，刻意展示外推失败。"""  # 类说明

    def __init__(self, max_len: int, dim: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.max_len = max_len  # 训练时见过的最大长度
        self.embed = nn.Embedding(max_len, dim)  # 位置表
        nn.init.normal_(self.embed.weight, std=0.05)  # 小随机初始化

    def forward(self, positions: torch.Tensor) -> torch.Tensor:  # 前向
        clipped = positions.clamp(max=self.max_len - 1)  # 保住可查下界
        table = self.embed(clipped)  # (T,D)
        inside = (positions < self.max_len).float()[:, None]  # 有效位置为 1
        return table * inside  # 越界位置变成零向量


class CausalAttention(nn.Module):  # 可切换位置编码的因果注意力
    """在 Q/K 上做 RoPE，或在注意力 logits 上加 relative bias / ALiBi。"""  # 类说明

    def __init__(self, dim: int, n_heads: int, pos_type: str) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.pos_type = pos_type  # 位置编码类型
        self.n_heads = n_heads  # 头数
        self.head_dim = dim // n_heads  # 每头维度
        self.max_rel = 32  # relative bias 覆盖的最大距离
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)  # 一次算 Q/K/V
        self.out = nn.Linear(dim, dim, bias=False)  # 输出投影
        if pos_type == "relative":  # 相对位置偏置
            self.rel_bias = nn.Parameter(torch.zeros(n_heads, 2 * self.max_rel + 1))  # 每头一个偏置表
        if pos_type == "alibi":  # ALiBi 线性距离惩罚
            exponents = torch.arange(1, n_heads + 1, dtype=torch.float32)  # 1..H
            slopes = 2.0 ** (-8.0 * exponents / n_heads)  # 每头的斜率
            self.register_buffer("slopes", slopes)  # 不可学习

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 前向
        batch, seq_len, dim = x.shape  # (B,T,C)
        qkv = self.qkv(x)  # (B,T,3C)
        q, k, v = qkv.chunk(3, dim=-1)  # 切成 Q/K/V
        shape = (batch, seq_len, self.n_heads, self.head_dim)  # 多头形状
        q = q.view(shape).transpose(1, 2)  # (B,H,T,D)
        k = k.view(shape).transpose(1, 2)  # (B,H,T,D)
        v = v.view(shape).transpose(1, 2)  # (B,H,T,D)
        if self.pos_type == "rope":  # RoPE 只旋转 Q 与 K
            cos, sin = build_rope(seq_len, self.head_dim, device=x.device)  # 当前长度旋转表
            cos = cos[None, None]  # 广播到 batch 与 head
            sin = sin[None, None]  # 广播到 batch 与 head
            q = apply_rope(q, cos, sin)  # 旋转 query
            k = apply_rope(k, cos, sin)  # 旋转 key
        scores = q @ k.transpose(-2, -1)  # (B,H,T,T)
        scores = scores / math.sqrt(self.head_dim)  # 缩放点积
        positions = torch.arange(seq_len, device=x.device)  # 位置下标 0..T-1
        if self.pos_type == "relative":  # 相对位置偏置
            rel = positions[:, None] - positions[None, :]  # query 减 key，过去为负
            rel = rel.clamp(-self.max_rel, self.max_rel)  # 超出范围截断
            bias = self.rel_bias[:, rel + self.max_rel]  # (H,T,T)
            scores = scores + bias.unsqueeze(0)  # 广播到 batch
        if self.pos_type == "alibi":  # ALiBi 距离线性惩罚
            distance = positions[None, :] - positions[:, None]  # key 减 query，过去为负
            bias = self.slopes[:, None, None] * distance[None, :, :]  # (H,T,T)
            scores = scores + bias.unsqueeze(0)  # 广播到 batch
        mask = torch.triu(  # 严格上三角为 True
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),  # 全 1 矩阵
            diagonal=1,  # 屏蔽未来位置
        )  # 因果 mask
        scores = scores.masked_fill(mask, float("-inf"))  # 未来位置置为 -inf
        attn = scores.softmax(dim=-1)  # 每行注意力权重
        out = attn @ v  # (B,H,T,D)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, dim)  # 合并多头
        return self.out(out), attn  # 返回输出与注意力


class PosBlock(nn.Module):  # Pre-LN block
    """LayerNorm + 因果注意力 + LayerNorm + ReLU FFN，均带残差。"""  # 类说明

    def __init__(self, dim: int, n_heads: int, ffn_hidden: int, pos_type: str) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = nn.LayerNorm(dim)  # 注意力前归一化
        self.attn = CausalAttention(dim, n_heads, pos_type)  # 位置感知注意力
        self.norm2 = nn.LayerNorm(dim)  # FFN 前归一化
        self.ffn = nn.Sequential(  # 两层 MLP
            nn.Linear(dim, ffn_hidden),  # 升维
            nn.ReLU(),  # 激活
            nn.Linear(ffn_hidden, dim),  # 降维
        )  # 结束 FFN

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 前向
        attn_out, attn = self.attn(self.norm1(x))  # 注意力分支
        x = x + attn_out  # 残差
        x = x + self.ffn(self.norm2(x))  # FFN 残差
        return x, attn  # 返回输出与权重


class PositionLM(nn.Module):  # 可切换位置编码的 decoder-only LM
    """输入嵌入按需加绝对位置编码，注意力内部可做 RoPE/relative/ALiBi/NoPE。"""  # 类说明

    def __init__(self, vocab_size: int, pos_type: str, train_len: int = 64, dim: int = 64, n_heads: int = 4, n_layers: int = 2, ffn_hidden: int = 128) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.pos_type = pos_type  # 位置编码类型
        self.token_embed = nn.Embedding(vocab_size, dim)  # 词嵌入
        nn.init.normal_(self.token_embed.weight, std=0.05)  # 小初始化
        if pos_type == "sinusoidal":  # 固定正弦位置
            self.pos_encoder = SinusoidalPosition(dim)  # 绝对位置编码
        elif pos_type == "learned":  # 可学习绝对位置
            self.pos_encoder = LearnedPosition(train_len, dim)  # 只覆盖训练长度
        self.blocks = nn.ModuleList(  # 堆叠 block
            [PosBlock(dim, n_heads, ffn_hidden, pos_type) for _ in range(n_layers)]  # 每层同构
        )  # 结束堆叠
        self.norm = nn.LayerNorm(dim)  # 最终归一化
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)  # 输出 logits
        self.lm_head.weight = self.token_embed.weight  # 共享词嵌入

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:  # 前向
        batch, seq_len = idx.shape  # (B,T)
        positions = torch.arange(seq_len, device=idx.device)  # 0..T-1
        x = self.token_embed(idx)  # (B,T,C)
        if self.pos_type in ("sinusoidal", "learned"):  # 绝对位置是加在输入上的
            x = x + self.pos_encoder(positions)  # 广播到 (B,T,C)
        attns: list[torch.Tensor] = []  # 记录每层注意力
        for block in self.blocks:  # 逐层前向
            x, attn = block(x)  # 通过一层
            attns.append(attn)  # 保存注意力
        x = self.norm(x)  # 最终归一化
        return self.lm_head(x), attns  # 返回 logits 与注意力


def total_params(model: nn.Module) -> int:  # 统计参数量
    """返回模型参数总量。"""  # 函数说明
    return sum(p.numel() for p in model.parameters())  # 累加参数
