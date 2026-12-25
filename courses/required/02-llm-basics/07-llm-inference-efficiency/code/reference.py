# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""LLM 推理效率机制实验：增量 KV cache、MHA/MQA/GQA 与 INT8 伪量化。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
from dataclasses import dataclass  # 配置数据类
import copy  # 深拷贝量化模型
import math  # 注意力缩放
import torch  # 导入 PyTorch
from torch import nn  # 神经网络模块


@dataclass  # 配置数据类
class GPTConfig:  # 小 decoder 超参数
    vocab_size: int = 128  # 词表大小
    max_seq_len: int = 1024  # 最大序列长度
    d_model: int = 64  # 隐藏维度
    n_layers: int = 2  # Transformer 层数
    n_heads: int = 4  # query head 数
    n_kv_heads: int = 4  # KV head 数
    d_ff: int = 128  # 前馈维度
    dropout: float = 0.0  # 保留字段（本实验不启用）


class RMSNorm(nn.Module):  # 均方根归一化
    def __init__(self, dim: int, eps: float = 1e-5) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.eps = eps  # 数值稳定项
        self.weight = nn.Parameter(torch.ones(dim))  # 可学习缩放

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()  # 均方根 (B,T,1)
        return self.weight * x / rms  # 归一化后缩放


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:  # 将 KV 头复制到 query 头数
    if n_rep == 1:  # MHA 无需复制
        return x  # 原样返回
    return x.repeat_interleave(n_rep, dim=1)  # (B,Hkv,T,D)->(B,Hq,T,D)


def scaled_dot_product_attention(  # 手写缩放点积注意力
    q: torch.Tensor,  # query (B,Hq,Tq,D)
    k: torch.Tensor,  # key (B,Hq,Tk,D)
    v: torch.Tensor,  # value (B,Hq,Tk,D)
    causal: bool = False,  # 是否使用因果 mask
) -> torch.Tensor:  # 返回 (B,Hq,Tq,D)
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))  # 相似度 (B,Hq,Tq,Tk)
    if causal:  # 仅整段前向需要因果约束
        tq = q.size(-2)  # 当前 query 长度
        tk = k.size(-2)  # key 总长度
        mask = torch.triu(torch.ones(tq, tk, device=q.device, dtype=torch.bool), diagonal=tk - tq + 1)  # 上三角为未来位置
        scores = scores.masked_fill(mask, float("-inf"))  # 屏蔽未来
    probs = scores.softmax(dim=-1)  # 注意力权重
    return probs @ v  # 加权求和


class Attention(nn.Module):  # 支持 MHA/MQA/GQA 的自注意力
    def __init__(self, cfg: GPTConfig) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        assert cfg.n_heads % cfg.n_kv_heads == 0  # KV 头数必须整除 query 头数
        self.n_heads = cfg.n_heads  # query 头数
        self.n_kv_heads = cfg.n_kv_heads  # KV 头数
        self.n_rep = cfg.n_heads // cfg.n_kv_heads  # 每个 KV 头复制的份数
        self.head_dim = cfg.d_model // cfg.n_heads  # 每个头的维度
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)  # Q 投影
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)  # K 投影
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)  # V 投影
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)  # 输出投影

    def forward(  # 前向
        self,  # 实例
        x: torch.Tensor,  # (B,T,d_model)
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,  # 过去的 KV
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:  # 输出与新 cache
        b, t, _ = x.shape  # 批大小与当前长度
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # (B,Hq,T,D)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B,Hkv,T,D)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B,Hkv,T,D)
        if cache is not None:  # 增量解码时拼接历史
            k = torch.cat([cache[0], k], dim=2)  # (B,Hkv,S+T,D)
            v = torch.cat([cache[1], v], dim=2)  # (B,Hkv,S+T,D)
        new_cache = (k, v)  # 下一个 token 要复用的 KV
        k_rep = repeat_kv(k, self.n_rep)  # (B,Hq,S,D)
        v_rep = repeat_kv(v, self.n_rep)  # (B,Hq,S,D)
        out = scaled_dot_product_attention(q, k_rep, v_rep, causal=t > 1)  # (B,Hq,T,D)
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)  # 合并多头
        return self.o_proj(out), new_cache  # (B,T,d_model)


class MLP(nn.Module):  # 前馈网络
    def __init__(self, dim: int, hidden: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.fc1 = nn.Linear(dim, hidden)  # 升维
        self.fc2 = nn.Linear(hidden, dim)  # 降维
        self.act = nn.GELU()  # 激活

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        return self.fc2(self.act(self.fc1(x)))  # (B,T,dim)


class Block(nn.Module):  # 预归一化 decoder block
    def __init__(self, cfg: GPTConfig) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.attn_norm = RMSNorm(cfg.d_model)  # attention 前归一化
        self.attn = Attention(cfg)  # 自注意力（支持 GQA）
        self.mlp_norm = RMSNorm(cfg.d_model)  # FFN 前归一化
        self.mlp = MLP(cfg.d_model, cfg.d_ff)  # 前馈

    def forward(  # 前向
        self,  # 实例
        x: torch.Tensor,  # (B,T,d_model)
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,  # 历史 KV
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:  # 输出与新 cache
        attn_out, new_cache = self.attn(self.attn_norm(x), cache)  # 残差前计算注意力
        x = x + attn_out  # attention 残差
        x = x + self.mlp(self.mlp_norm(x))  # FFN 残差
        return x, new_cache  # 返回隐藏状态与 cache


class TinyGPT(nn.Module):  # 小 decoder-only Transformer
    def __init__(self, cfg: GPTConfig) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.cfg = cfg  # 记录配置
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)  # token 嵌入
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)  # 可学习位置嵌入
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])  # 堆叠 block
        self.norm = RMSNorm(cfg.d_model)  # 输出归一化
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # lm head

    def forward(  # 前向
        self,  # 实例
        tokens: torch.Tensor,  # (B,T) 整数 token
        caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,  # 每层历史 KV
        start_pos: int = 0,  # 当前段的起始位置
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:  # logits 与新 caches
        b, t = tokens.shape  # 批大小与当前长度
        positions = torch.arange(start_pos, start_pos + t, device=tokens.device)  # 位置下标
        x = self.tok_emb(tokens) + self.pos_emb(positions).unsqueeze(0)  # (B,T,d_model)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []  # 收集新 cache
        for layer_index, block in enumerate(self.blocks):  # 逐层
            past = caches[layer_index] if caches is not None else None  # 取该层历史
            x, new_cache = block(x, past)  # 当前层前向
            new_caches.append(new_cache)  # 保存该层新 KV
        logits = self.head(self.norm(x))  # (B,T,vocab)
        return logits, new_caches  # 返回 logits 与 caches


@torch.no_grad()  # 推理不需要梯度
def incremental_logits(  # 逐 token 解码得到与整段一致的 logits
    model: TinyGPT,  # 小 decoder
    tokens: torch.Tensor,  # (B,T) 提示 token
) -> torch.Tensor:  # 返回 (B,T,vocab)
    caches = None  # 初始无 KV cache
    outputs = []  # 收集每步 logits
    for position in range(tokens.size(1)):  # 逐位置
        step = tokens[:, position:position + 1]  # (B,1)
        logits, caches = model(step, caches, start_pos=position)  # 复用并更新 cache
        outputs.append(logits)  # 记录该位置 logits
    return torch.cat(outputs, dim=1)  # (B,T,vocab)


def kv_cache_bytes(  # KV cache 字节数公式
    n_layers: int,  # 层数
    n_kv_heads: int,  # 每层 KV 头数
    head_dim: int,  # 每头维度
    batch: int,  # 批大小
    seq_len: int,  # 序列长度
    dtype_bytes: int = 2,  # 每个元素字节数
) -> int:  # 返回字节数
    return 2 * n_layers * n_kv_heads * head_dim * batch * seq_len * dtype_bytes  # K 与 V 两份


def measured_cache_bytes(caches: list[tuple[torch.Tensor, torch.Tensor]]) -> int:  # 实际 cache 张量字节数
    total = 0  # 累加
    for k, v in caches:  # 每层
        total += k.numel() * k.element_size()  # K 部分
        total += v.numel() * v.element_size()  # V 部分
    return total  # 返回总字节


def quantize_weight_per_channel(weight: torch.Tensor) -> torch.Tensor:  # 逐输出通道对称 INT8 伪量化
    scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0  # 每行一个 scale
    quantized = torch.round(weight / scale).clamp(-127.0, 127.0)  # INT8 整数网格
    return quantized * scale  # 反量化回 float


def fake_quantize_model(model: TinyGPT) -> TinyGPT:  # 只量化线性层权重的 toy
    qmodel = copy.deepcopy(model)  # 不修改原模型
    with torch.no_grad():  # 量化无需梯度
        for module in qmodel.modules():  # 遍历子模块
            if isinstance(module, nn.Linear):  # 只处理线性层
                module.weight.copy_(quantize_weight_per_channel(module.weight))  # 覆盖为反量化权重
    return qmodel  # 返回伪量化模型


def count_parameters(model: nn.Module) -> int:  # 参数量
    return sum(p.numel() for p in model.parameters())  # 累加
