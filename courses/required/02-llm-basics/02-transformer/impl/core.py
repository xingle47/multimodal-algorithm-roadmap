"""A tiny decoder-only Transformer implemented for teaching.

This file intentionally avoids `nn.Transformer` and `nn.MultiheadAttention`:
the attention math is written out directly so every tensor shape is visible.
"""

from __future__ import annotations  # 允许类型注解延迟求值，Python 3.7+ 的写法
import math  # 导入 sqrt/log，供缩放点积和正弦位置编码使用
import torch  # 导入 PyTorch 主包
from torch import nn  # 导入 nn，后面使用 Linear/Embedding/LayerNorm/ModuleList 等层


def build_sinusoidal_positions(max_len: int, d_model: int) -> torch.Tensor:  # 构造原始 Transformer 风格的正弦位置编码
    assert d_model % 2 == 0  # 奇偶位置分别用 sin/cos 配对，因此维数必须是偶数
    positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)，给每个时间步一个整数位置
    div_terms = torch.exp(  # exp(-2i/d_model * log(10000))，不同维度有不同频率
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)  # 取偶数维 0,2,4,...
    )  # div_terms 形状为 (d_model/2,)
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)  # 先创建全零矩阵存放编码
    pe[:, 0::2] = torch.sin(positions * div_terms)  # 偶数维填 sin；0::2 是带步长的切片
    pe[:, 1::2] = torch.cos(positions * div_terms)  # 奇数维填 cos，与 sin 成对
    return pe  # 返回 (max_len, d_model) 的固定编码


class CausalSelfAttention(nn.Module):  # 因果多头自注意力：只能看见当前及之前的 token
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:  # 初始化参数
        super().__init__()  # 调用 nn.Module 的构造函数，注册参数；Python 继承的常见写法
        assert d_model % n_heads == 0  # 每个头的维度 d_model/n_heads 必须是整数
        self.n_heads = n_heads  # 保存头数，forward 里 reshape 用
        self.head_dim = d_model // n_heads  # 单个头的维度
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)  # 一个线性层同时生成 Q/K/V，输出 3C 维
        self.proj = nn.Linear(d_model, d_model)  # 多头拼接后的输出投影
        self.attn_drop = nn.Dropout(dropout)  # 对注意力权重做 dropout，训练时随机丢一些连接
        self.out_drop = nn.Dropout(dropout)  # 对注意力的最终输出做 dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, C)，B=batch，T=时间步，C=模型宽度
        B, T, C = x.shape  # 这里用 Python 解包；x.shape 是 torch.Size 对象
        qkv = self.qkv(x)  # (B, T, 3C) 的线性投影
        q, k, v = qkv.chunk(3, dim=-1)  # 沿最后一维切成三份，各为 (B, T, C)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # view 重排后 transpose 交换时间与头，得到 (B,H,T,D)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # K 同样变成 (B,H,T,D)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # V 同样变成 (B,H,T,D)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B,H,T,T)；@ 是批量矩阵乘；除 sqrt(D) 防止 softmax 过尖
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))  # 下三角全 True，表示允许看到的位置
        scores = scores.masked_fill(~causal[None, None, :, :], float("-inf"))  # 把上三角设为 -inf；None 相当于 unsqueeze
        attn = torch.softmax(scores, dim=-1)  # 每一行做 softmax，得到每个 query 对所有 key 的注意力分布
        attn = self.attn_drop(attn)  # 训练时随机丢弃注意力权重
        out = attn @ v  # (B,H,T,D) @ (B,H,T,D) -> (B,H,T,D)，V 按注意力加权求和
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # 换回 (B,T,H,D)，合并头；contiguous 保证 view 可用
        out = self.proj(out)  # 输出线性投影，混合多个头的表示
        return self.out_drop(out)  # dropout 后输出，形状仍然是 (B,T,C)


class TransformerBlock(nn.Module):  # 一个最小的 pre-norm 残差块
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:  # 构造函数
        super().__init__()  # 初始化 nn.Module
        self.norm1 = nn.LayerNorm(d_model)  # 注意力前的 LayerNorm；对最后一维做归一化
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)  # 用上面的因果自注意力模块
        self.drop1 = nn.Dropout(dropout)  # 注意力分支的残差 dropout
        self.norm2 = nn.LayerNorm(d_model)  # FFN 前的 LayerNorm
        self.mlp = nn.Sequential(  # Sequential 把多个层按顺序串起来，forward 时依次调用
            nn.Linear(d_model, 4 * d_model),  # 先升维到 4C，给 MLP 更大的中间空间
            nn.GELU(),  # 平滑激活函数；原始论文用 ReLU，这里用现代 Transformer 常用的 GELU
            nn.Linear(4 * d_model, d_model),  # 再降回 C，输出与输入同维才能做残差相加
            nn.Dropout(dropout),  # MLP 输出 dropout
        )  # 结束 Sequential
        self.drop2 = nn.Dropout(dropout)  # FFN 分支的残差 dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,T,C)
        x = x + self.drop1(self.attn(self.norm1(x)))  # 残差连接：先归一化，再算注意力，再加回原 x
        x = x + self.drop2(self.mlp(self.norm2(x)))  # 第二个残差连接：先归一化，再过 MLP，再加回原 x
        return x  # 输出形状与输入相同，可堆叠多层


class MiniTransformerLM(nn.Module):  # 很小的字符级 decoder-only 语言模型
    def __init__(  # 初始化模型
        self,  # 当前实例
        vocab_size: int,  # 词表大小（这里等于字符种类数）
        d_model: int,  # 模型宽度
        n_heads: int,  # 注意力头数
        n_layers: int,  # Transformer block 数量
        max_seq_len: int,  # 最大上下文长度
        dropout: float = 0.0,  # dropout 比例
    ) -> None:  # 无返回值
        super().__init__()  # 调用父类构造函数
        self.max_seq_len = max_seq_len  # 保存上下文长度，generate 时会用到
        self.token_embedding = nn.Embedding(vocab_size, d_model)  # 查表把整数 token 变成 C 维向量
        self.register_buffer(  # register_buffer 把编码登记为 buffer：随模型 .to(device) 移动，但不是可训练参数
            "position",  # buffer 的名字，后面通过 self.position 访问
            build_sinusoidal_positions(max_seq_len, d_model),  # 固定的正弦位置编码 (max_seq_len, C)
            persistent=False,  # 不写入 state_dict，换模型时不需要保存这个常数
        )  # 结束 register_buffer
        self.drop = nn.Dropout(dropout)  # 对 token + position 的输入做 dropout
        self.blocks = nn.ModuleList(  # ModuleList 是专门管理子模块的 Python 列表，自动注册参数并随模型移动
            [TransformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)]  # 列表推导式创建 n_layers 个 block
        )  # 结束 ModuleList
        self.final_norm = nn.LayerNorm(d_model)  # 最后一个 block 后的归一化
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)  # 把隐藏表示映射成词表 logits；bias=False 是常见简化

    def forward(self, idx: torch.Tensor) -> torch.Tensor:  # idx: (B, T) 的整数 token；返回 (B,T,vocab_size) logits
        B, T = idx.shape  # 取 batch 和序列长度
        assert T <= self.max_seq_len, "序列长度超过 max_seq_len，请截断或增大模型配置"  # 防止越界访问位置编码
        x = self.token_embedding(idx)  # (B,T,C) 的 token 向量
        x = x + self.position[:T].unsqueeze(0)  # 加位置编码；unsqueeze(0) 把 (T,C) 广播成 (1,T,C)
        x = self.drop(x)  # 输入 dropout
        for block in self.blocks:  # 逐个经过 Transformer block；for 是 Python 的迭代语法
            x = block(x)  # 每个 block 内部都做残差更新
        x = self.final_norm(x)  # 标准的最后归一化
        return self.lm_head(x)  # 线性层输出每个位置对所有字符的未归一化 logits

    @torch.no_grad()  # 生成阶段不需要反向传播，关闭 autograd 可以省内存并加速
    def generate(  # 自回归生成函数
        self,  # 当前实例
        idx: torch.Tensor,  # 初始 prompt，形状 (B, T)
        max_new_tokens: int,  # 要生成多少个新 token
        temperature: float = 1.0,  # 采样温度，越小越确定性，越大越随机
        top_k: int | None = None,  # 只在概率最高的 top_k 个 token 里采样；None 表示不限制
    ) -> torch.Tensor:  # 返回拼接后的 token 张量 (B, T + max_new_tokens)
        for _ in range(max_new_tokens):  # Python 的 range：重复执行生成步
            idx_cond = idx[:, -self.max_seq_len :]  # 保留最近 max_seq_len 个 token，防止超上下文
            logits = self(idx_cond)[:, -1, :] / temperature  # 前向；只取最后一个位置的 logits；除以 T 控制随机性
            probs = torch.softmax(logits, dim=-1)  # softmax 归一化成概率分布
            if top_k is None:  # 不限制候选集
                next_token = torch.multinomial(probs, num_samples=1)  # 按概率采样一个 token；multinomial 支持批量
            else:  # 只在 top-k 里采样
                k = min(top_k, probs.size(-1))  # 防止 top_k 大于词表大小
                topk_probs, topk_ids = torch.topk(probs, k=k, dim=-1)  # topk_probs/topk_ids 形状是 (B,k)
                sampled_pos = torch.multinomial(topk_probs, num_samples=1)  # 在 top-k 概率里采样，返回 (B,1) 的位置
                next_token = torch.gather(topk_ids, dim=1, index=sampled_pos)  # gather 按位置取回真实 token id，形状 (B,1)
            idx = torch.cat([idx, next_token], dim=1)  # 拼接 token；dim=1 沿时间维增长
        return idx  # 返回完整序列
