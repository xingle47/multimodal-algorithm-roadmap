# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""LLM 基础组件的最小机制实现：BPE、RMSNorm、SwiGLU、因果注意力与采样。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import math  # 注意力缩放用平方根
import re  # BPE 预切词正则
from collections import Counter  # BPE 词频统计

import torch  # 张量与自动微分
import torch.nn.functional as F  # 激活函数与函数式接口
from torch import nn  # 神经网络模块


def bpe_pretokenize(text: str) -> list[str]:  # 预切词
    """把文本切成单词/数字/空白/标点，保证编码可逆。"""  # 函数说明
    pattern = r"\s+|[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]"  # 空白、字母、数字、单字符标点
    return re.findall(pattern, text)  # 返回预切词列表


def bpe_train(text: str, num_merges: int) -> tuple[list[tuple[str, str]], list[str]]:  # 训练简化版 BPE
    """在预切词后的词频上反复合并最高频相邻符号对，返回合并表与词表。"""  # 函数说明
    pretokens = bpe_pretokenize(text)  # 预切词的词型列表
    counts = Counter(pretokens)  # 每个词型的出现频次
    words = {word: list(word) for word in counts}  # 词型 -> 初始字符序列
    merges: list[tuple[str, str]] = []  # 合并历史
    for _ in range(num_merges):  # 进行指定次数的合并
        pair_counts: Counter = Counter()  # 候选相邻符号对的加权频次
        for word, count in counts.items():  # 遍历每个词型
            symbols = words[word]  # 当前符号序列
            for left, right in zip(symbols, symbols[1:]):  # 所有相邻符号对
                pair_counts[(left, right)] += count  # 按词频加权计数
        if not pair_counts:  # 没有可合并的符号对
            break  # 提前结束
        best, frequency = pair_counts.most_common(1)[0]  # 取最高频符号对
        if frequency < 2:  # 只出现一次的对收益太小
            break  # 提前结束
        merges.append(best)  # 记录本次合并
        merged = best[0] + best[1]  # 合并后的新符号
        for word in words:  # 所有词型中应用该合并
            symbols = words[word]  # 当前符号序列
            out: list[str] = []  # 合并后的新序列
            i = 0  # 扫描下标
            while i < len(symbols):  # 逐个符号扫描
                hit = i + 1 < len(symbols)  # 是否还有下一个符号
                if hit and (symbols[i], symbols[i + 1]) == best:  # 命中最高频对
                    out.append(merged)  # 写入合并结果
                    i += 2  # 跳过一个符号
                else:  # 未命中
                    out.append(symbols[i])  # 原样保留
                    i += 1  # 前进一个符号
            words[word] = out  # 更新该词型的符号序列
    chars = {ch for word in counts for ch in word}  # 所有初始字符
    merged_tokens = {a + b for a, b in merges}  # 所有合并产物
    vocab = sorted(chars | merged_tokens)  # 最终词表
    return merges, vocab  # 返回合并表与词表


def bpe_encode(text: str, merges: list[tuple[str, str]]) -> list[str]:  # 按合并表编码
    """对每个预切词依次应用合并规则，返回符号序列。"""  # 函数说明
    tokens: list[str] = []  # 输出符号序列
    for word in bpe_pretokenize(text):  # 每个预切词独立编码
        symbols = list(word)  # 初始字符序列
        for pair in merges:  # 按训练顺序应用合并
            merged = pair[0] + pair[1]  # 合并后的符号
            out: list[str] = []  # 新序列
            i = 0  # 扫描下标
            while i < len(symbols):  # 逐个符号扫描
                hit = i + 1 < len(symbols)  # 是否还有下一个符号
                if hit and (symbols[i], symbols[i + 1]) == pair:  # 命中该合并规则
                    out.append(merged)  # 写入合并结果
                    i += 2  # 跳过两个符号
                else:  # 未命中
                    out.append(symbols[i])  # 原样保留
                    i += 1  # 前进一个符号
            symbols = out  # 更新当前序列
        tokens.extend(symbols)  # 拼接该预切词的符号
    return tokens  # 返回符号序列


def bpe_decode(tokens: list[str], merges: list[tuple[str, str]]) -> str:  # 解码
    """把符号序列还原成文本（符号本身就是字符串）。"""  # 函数说明
    return "".join(tokens)  # 直接拼接即还原


class RMSNorm(nn.Module):  # 均方根归一化
    """x * rsqrt(mean(x^2) + eps) * weight，不减均值。"""  # 类说明

    def __init__(self, dim: int, eps: float = 1e-5) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.eps = eps  # 数值稳定项
        self.weight = nn.Parameter(torch.ones(dim))  # 可学习的逐通道缩放

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        variance = x.pow(2).mean(dim=-1, keepdim=True)  # 每 token 的均方值
        normalized = x * torch.rsqrt(variance + self.eps)  # 只除均方根，不中心化
        return self.weight * normalized  # 逐通道缩放


class SwiGLU(nn.Module):  # SwiGLU 前馈网络
    """SwiGLU(x) = w2(silu(w1 x) * w3 x)，三个矩阵、无偏置。"""  # 类说明

    def __init__(self, dim: int, hidden: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.w1 = nn.Linear(dim, hidden, bias=False)  # 门控分支
        self.w3 = nn.Linear(dim, hidden, bias=False)  # 线性分支
        self.w2 = nn.Linear(hidden, dim, bias=False)  # 输出投影

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        gate = F.silu(self.w1(x))  # silu 门控
        value = self.w3(x)  # 线性分支
        return self.w2(gate * value)  # 逐元素相乘后投影


class ReLUFFN(nn.Module):  # 基础两层前馈网络
    """ReLU FFN(x) = w2(relu(w1 x))，只有两个矩阵。"""  # 类说明

    def __init__(self, dim: int, hidden: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.w1 = nn.Linear(dim, hidden, bias=False)  # 升维投影
        self.w2 = nn.Linear(hidden, dim, bias=False)  # 降维投影

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        return self.w2(F.relu(self.w1(x)))  # ReLU 后投影


class CausalSelfAttention(nn.Module):  # 因果自注意力
    """多头自注意力 + 下三角因果 mask，返回输出与注意力权重。"""  # 类说明

    def __init__(self, dim: int, n_heads: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.n_heads = n_heads  # 头数
        self.head_dim = dim // n_heads  # 每头维度
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)  # 一次算出 Q/K/V
        self.out = nn.Linear(dim, dim, bias=False)  # 输出投影

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 前向
        batch, seq_len, dim = x.shape  # 输入形状 (B,T,C)
        qkv = self.qkv(x)  # (B,T,3C)
        q, k, v = qkv.chunk(3, dim=-1)  # 切成 Q/K/V
        shape = (batch, seq_len, self.n_heads, self.head_dim)  # 多头形状
        q = q.view(shape).transpose(1, 2)  # (B,H,T,D)
        k = k.view(shape).transpose(1, 2)  # (B,H,T,D)
        v = v.view(shape).transpose(1, 2)  # (B,H,T,D)
        scores = q @ k.transpose(-2, -1)  # (B,H,T,T)
        scores = scores / math.sqrt(self.head_dim)  # 缩放点积
        mask = torch.triu(  # 上三角为 True
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),  # 全 1 矩阵
            diagonal=1,  # 保留严格上三角
        )  # 屏蔽未来位置
        scores = scores.masked_fill(mask, float("-inf"))  # 未来位置置为 -inf
        attn = scores.softmax(dim=-1)  # 每行归一化的注意力
        out = attn @ v  # (B,H,T,D)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, dim)  # 合并多头 (B,T,C)
        return self.out(out), attn  # 返回输出与权重


class Block(nn.Module):  # Pre-LN Transformer block
    """x = x + attn(norm1(x)); x = x + ffn(norm2(x))，残差直连。"""  # 类说明

    def __init__(self, dim: int, n_heads: int, ffn_hidden: int, ffn_type: str, norm_type: str) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm1 = RMSNorm(dim) if norm_type == "rms" else nn.LayerNorm(dim)  # 注意力前的归一化
        self.attn = CausalSelfAttention(dim, n_heads)  # 因果注意力
        self.norm2 = RMSNorm(dim) if norm_type == "rms" else nn.LayerNorm(dim)  # FFN 前的归一化
        self.ffn = SwiGLU(dim, ffn_hidden) if ffn_type == "swiglu" else ReLUFFN(dim, ffn_hidden)  # 两种 FFN

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 前向
        attn_out, attn = self.attn(self.norm1(x))  # 归一化后做注意力
        x = x + attn_out  # 残差连接
        x = x + self.ffn(self.norm2(x))  # 残差连接 FFN
        return x, attn  # 返回输出与注意力


class TinyLM(nn.Module):  # 小型 decoder-only 语言模型
    """字符级 tokenizer + 可学习位置编码 + Pre-LN block + 共享 lm_head。"""  # 类说明

    def __init__(self, vocab_size: int, dim: int = 176, n_layers: int = 4, n_heads: int = 4, ffn_hidden: int = 384, ffn_type: str = "relu", norm_type: str = "ln", max_len: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.max_len = max_len  # 最大上下文长度
        self.token_embed = nn.Embedding(vocab_size, dim)  # 输入 token 嵌入
        self.pos_embed = nn.Embedding(max_len, dim)  # 可学习绝对位置嵌入
        nn.init.normal_(self.token_embed.weight, std=0.02)  # 小标准差初始化，初始 logits 不会爆炸
        nn.init.normal_(self.pos_embed.weight, std=0.02)  # 位置嵌入同样小初始化
        self.blocks = nn.ModuleList(  # 堆叠 block
            [Block(dim, n_heads, ffn_hidden, ffn_type, norm_type) for _ in range(n_layers)]  # 每层结构相同
        )  # 结束堆叠
        self.norm = RMSNorm(dim) if norm_type == "rms" else nn.LayerNorm(dim)  # 最终归一化
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)  # 输出词表 logits
        self.lm_head.weight = self.token_embed.weight  # 输入输出共享权重

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:  # 前向
        batch, seq_len = idx.shape  # (B,T)
        positions = torch.arange(seq_len, device=idx.device)  # 位置下标 0..T-1
        x = self.token_embed(idx) + self.pos_embed(positions)  # (B,T,C)
        attns: list[torch.Tensor] = []  # 每层注意力权重
        for block in self.blocks:  # 逐层前向
            x, attn = block(x)  # 通过一个 block
            attns.append(attn)  # 记录注意力
        x = self.norm(x)  # 最终归一化
        logits = self.lm_head(x)  # (B,T,V)
        return logits, attns  # 返回 logits 与注意力


def sampling_probs(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:  # 解码过滤
    """对一维 logits 应用 temperature / top-k / top-p 过滤，返回概率分布。"""  # 函数说明
    scaled = logits / max(temperature, 1e-6)  # 温度缩放
    probs = torch.softmax(scaled, dim=-1)  # 基础概率
    if top_k > 0:  # 启用 top-k
        k = min(top_k, probs.numel())  # 不能超过词表大小
        keep = torch.topk(probs, k).indices  # 概率最高的 k 个
        mask = torch.zeros_like(probs, dtype=torch.bool)  # 掩码
        mask[keep] = True  # 只保留 top-k
        probs = probs * mask  # 过滤
        probs = probs / probs.sum()  # 重新归一化
    if top_p < 1.0:  # 启用 top-p
        sorted_probs, sorted_ids = torch.sort(probs, descending=True)  # 从大到小排序
        cumulative = torch.cumsum(sorted_probs, dim=-1)  # 累积概率
        keep_mask = cumulative - sorted_probs < top_p  # 加入后累计超过 p 的 token 被丢弃
        filtered = torch.zeros_like(probs)  # 过滤后的分布
        filtered[sorted_ids] = sorted_probs * keep_mask  # 按原下标写回
        probs = filtered / filtered.sum()  # 重新归一化
    return probs  # 返回过滤后的概率


def sample_token(probs: torch.Tensor, generator: torch.Generator) -> int:  # 采样一个 token
    """按给定概率分布采样一个词表下标。"""  # 函数说明
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())  # 随机采样


@torch.no_grad()  # 生成不需要梯度
def generate(model: TinyLM, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0, generator: torch.Generator | None = None) -> torch.Tensor:  # 自回归生成
    """给定 batch=1 的 prompt，逐 token 生成并返回完整序列。"""  # 函数说明
    for _ in range(max_new_tokens):  # 逐 token 生成
        context = idx[:, -model.max_len:]  # 截断到最大上下文
        logits, _ = model(context)  # (B,T,V)
        last = logits[0, -1]  # 最后一个位置的 logits (V,)
        probs = sampling_probs(last, temperature, top_k, top_p)  # 过滤后的分布
        next_id = sample_token(probs, generator) if generator is not None else int(torch.multinomial(probs, 1).item())  # 采样下一个 token
        idx = torch.cat([idx, torch.tensor([[next_id]], device=idx.device)], dim=1)  # 拼接 (B,T+1)
    return idx  # 返回生成序列


def total_params(model: nn.Module) -> int:  # 统计参数量
    """返回模型参数总量。"""  # 函数说明
    return sum(p.numel() for p in model.parameters())  # 累加每个参数张量
