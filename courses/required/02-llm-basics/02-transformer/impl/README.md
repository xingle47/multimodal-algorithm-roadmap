# Transformer 最小实现：从字符到下一个字符

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课不是复刻完整的 encoder-decoder 翻译模型，而是实现 VLM 语言骨干最常用的一小块：**因果多头自注意力 + Transformer block + 字符级语言模型**。

## 1. 一句话理解

给模型一段字符序列，让它预测下一个字符。训练完成后，模型能根据前文逐步生成文本。

## 2. 是什么

原始论文 *Attention Is All You Need* 提出的是 encoder-decoder Transformer，用来做机器翻译。这里保留它的三个核心思想：

1. **Self-attention**：序列中每个位置都可以“看”其他位置，并按相关性加权汇总信息。
2. **Multi-head**：把表示拆成多个头，分别学习不同的关系，再拼回去。
3. **Transformer block**：Attention + 前馈网络（FFN），外面加残差连接和 LayerNorm。

为了便于做语言模型，这里使用现代 decoder-only 结构（类似 GPT）：只有因果自注意力，没有 encoder-decoder 交叉注意力。

## 3. 为什么这样设计

### 3.1 为什么需要自注意力

RNN 需要按时间步递归，不易并行；CNN 的局部感受野需要堆很多层。自注意力让每个位置直接与所有位置交互，路径长度短、可并行。

核心公式：

```text
Attention(Q, K, V) = softmax(Q Kᵀ / sqrt(d_k) + mask) V
```

- `Q`：当前 token 想“查询”的信息；
- `K`：每个 token 能提供的“索引”；
- `V`：真正要汇总的内容；
- `sqrt(d_k)`：防止点积太大，让 softmax 进入饱和区、梯度变小；
- `mask`：decoder 不能偷看未来，因此将上三角设为 `-inf`。

### 3.2 为什么要多头

一个注意力头只能形成一种相似度模式。多头把 `d_model` 拆成 `n_heads` 份，每个头独立计算，再拼接并做输出投影。这样模型可以同时关注不同位置、不同语义关系。

### 3.3 为什么要有因果 mask

语言模型在位置 `t` 只能使用 `≤ t` 的信息，否则训练时“看答案”会变成作弊。因果 mask 是一个下三角矩阵：

```text
[1 0 0 ...]
[1 1 0 ...]
[1 1 1 ...]
```

`1` 表示可以看，`0` 的位置被设为 `-inf`，softmax 后概率为 0。

### 3.4 为什么要残差和 LayerNorm

- **残差**：`x + sublayer(x)`，让信息和梯度可以走捷径，深层网络更容易训练。
- **LayerNorm**：对最后一维归一化，稳定激活分布。本实现用 pre-norm（先归一化再进子层），这比原始论文的 post-norm 更常见于现代 decoder。
- **FFN**：对每个位置独立做升维、非线性和降维，提供 token 级的非线性变换。

### 3.5 为什么需要位置编码

自注意力本身不包含顺序信息。这里用正弦/余弦位置编码（`register_buffer` 存成固定常量），使模型知道“第几个 token”。

## 4. 数据流与张量形状

设：

- `B = 32`：batch size；
- `T = 64`：上下文长度；
- `C = 128`：`d_model`；
- `H = 4`：头数；
- `D = 32`：每个头的维度，`D = C / H`；
- `V = 61`：字符词表大小。

```text
idx                       (B, T)                字符 id
  │ Embedding
  ▼
token_vectors             (B, T, C)             每个 token 的 C 维向量
  │ + position[:T]
  ▼
x                         (B, T, C)
  │
  ▼
┌──────────── TransformerBlock × 2 ────────────┐
│ LayerNorm                                    │
│   → qkv Linear: (B,T,C) → (B,T,3C)           │
│   → reshape/transpose: Q,K,V = (B,H,T,D)     │
│   → scores = QKᵀ/sqrt(D): (B,H,T,T)          │
│   → causal mask + softmax: (B,H,T,T)         │
│   → attn @ V: (B,H,T,D)                      │
│   → merge heads: (B,T,C) → output Linear      │
│   → dropout → add to x（残差）                │
│ LayerNorm → Linear(4C) → GELU → Linear(C)     │
│   → dropout → add to x（残差）                │
└───────────────────────────────────────────────┘
  │
  ▼
final_norm                (B, T, C)
  │ lm_head: Linear(C, V)
  ▼
logits                    (B, T, V)
  │ 与右移一位的标签算 cross_entropy
  ▼
loss                      标量
```

## 5. 核心函数与“是什么 / 为什么 / 怎么做”

### 5.1 `build_sinusoidal_positions(max_len, d_model)`

- **是什么**：生成固定的位置编码矩阵。
- **为什么**：自注意力对位置不敏感，需要显式注入位置信息。
- **怎么做**：偶数维用 `sin`，奇数维用 `cos`；不同维的频率不同，越靠后的维度周期越长。

### 5.2 `CausalSelfAttention.forward(x)`

- **是什么**：多头因果自注意力。
- **为什么**：让每个位置聚合前文信息，同时防止看到未来。
- **怎么做**：
  1. 一次线性投影得到 `qkv`；
  2. `chunk(3)` 拆成 Q/K/V；
  3. `view` 和 `transpose` 重排成 `(B, H, T, D)`；
  4. 点积、缩放、mask、softmax；
  5. 加权求和 V，`transpose` 回来后 `contiguous().view` 合并头；
  6. 输出投影和 dropout。

### 5.3 `TransformerBlock.forward(x)`

- **是什么**：注意力子层 + FFN 子层的堆叠。
- **为什么**：注意力负责跨位置混合，FFN 负责逐位置变换。
- **怎么做**：pre-norm 后进入子层，再把子层输出加回原输入。

### 5.4 `MiniTransformerLM.forward(idx)`

- **是什么**：字符级 decoder-only 语言模型。
- **为什么**：训练目标简单，适合验证 Transformer 核心数据流。
- **怎么做**：
  1. token embedding；
  2. 加位置编码；
  3. 堆叠 Transformer block；
  4. final norm；
  5. 线性层输出词表 logits。

### 5.5 `MiniTransformerLM.generate(idx, ...)`

- **是什么**：自回归生成。
- **为什么**：训练 loss 不是直观输出，需要用生成验证模型确实学到序列模式。
- **怎么做**：每次只取最后一个位置的 logits，按温度/top-k 采样，追加到序列，重复。

## 6. Python 语法与 nn 方法速查

代码里逐行标注，重点包括：

- `from __future__ import annotations`：让类型注解延迟求值，便于表达复杂类型。
- `super().__init__()`：必须调用 `nn.Module` 的构造函数，否则参数/子模块注册不完整。
- `nn.ModuleList([...])`：不能用普通 Python list 惰性保存子模块；`ModuleList` 会自动注册参数并支持 `.to(device)`。
- `register_buffer(..., persistent=False)`：登记不作为参数、但需要随模型移动的常量（这里是位置编码）。
- `x.view(...).transpose(...).contiguous()`：`view` 要求内存连续；`transpose` 后要 `contiguous`。
- `causal[None, None, :, :]`：用 `None` 增加广播维度，等价于 `unsqueeze`。
- `masked_fill(~mask, -inf)`：逻辑非 `~` 得到应屏蔽的位置，`masked_fill` 依赖布尔 mask。
- `@`：矩阵乘法，等价于 `torch.matmul`；`@torch.no_grad()`：装饰器，关闭这个方法的梯度记录。
- `torch.multinomial`：按概率分布采样；配合 `torch.topk` + `torch.gather` 实现 top-k 采样。
- `torch.cat([idx, next_token], dim=1)`：沿时间维拼接生成结果。

## 7. 实验：在真实文本上验证

- 数据：Tiny Shakespeare（char-rnn 仓库中的公开文本），本地 `data/tinyshakespeare.txt`，由 [prepare_datasets.py](../../../../../scripts/prepare_datasets.py) 准备；取前 80,000 字符。
- 任务：字符级 next-token prediction。
- 配置：`B=32, T=64, C=128, H=4, layers=2, dropout=0, steps=500, AdamW, lr=3e-3`。
- 设备：RTX 5090，项目 `.venv`。
- 实际运行结果见 [results.md](results.md)。

## 8. 读结果时要注意什么

- **loss 下降**说明模型学到了训练文本的统计规律，不代表学会了语义。
- 字符级模型只能验证结构、梯度流和生成流程，不等于完整的预训练语言模型。
- 生成文本有拼写和对话结构痕迹，但语法/语义很弱；这正是小模型 + 小数据的预期现象。
- 这个实现的 `val_loss` 是 20 个随机验证 batch 的平均值，不是严格的 perplexity 评测。

## 9. 与原论文/官方实现的差异

| 项目 | 原论文 | 本实现 |
|---|---|---|
| 结构 | encoder-decoder 翻译模型 | decoder-only 语言模型 |
| 位置编码 | 正弦/余弦 | 同样用正弦/余弦（简化为固定 buffer） |
| 归一化 | post-norm | pre-norm（现代 decoder 常见） |
| 激活 | ReLU | GELU |
| 任务 | 机器翻译 | 字符级语言模型 |
| 训练规模 | 大规模 GPU/TPU | 500 steps 可行性验证 |
| 官方代码 | Tensor2Tensor（TensorFlow） | 手写 PyTorch 教学实现 |

官方链接和完整资源见 [课程 README](../README.md)。PyTorch 学习对照可以先看 [The Annotated Transformer](https://github.com/harvardnlp/annotated-transformer) 和 [nanoGPT](https://github.com/karpathy/nanoGPT)。

## 10. 读后自测

1. 为什么除以 `sqrt(d_k)`？不除会怎样？
2. shape `(B,H,T,T)` 的每个维度分别代表什么？
3. 如果把 `causal` 的 `~` 去掉，训练会发生什么？
4. 为什么 `ModuleList` 不能直接用 Python list 替代？
5. 生成时为什么只取最后一个位置的 logits？
6. 如果用 post-norm，残差公式和代码会怎么改？

## 11. 如何运行

```bash
# 在仓库根目录
.venv\Scripts\python courses\required\02-llm-basics\02-transformer\impl\run.py
```

复现前确认 `data/tinyshakespeare.txt` 存在；数据下载与本地环境见 [RTX 5090 环境](../../../../../docs/rtx5090-setup.md)。

## 12. 下一步

- 把 `CausalSelfAttention` 加上 dropout 和 warmup schedule，观察训练稳定性；
- 用同样的结构实现一个 encoder-decoder 翻译玩具任务；
- 阅读 [The Annotated Transformer](https://github.com/harvardnlp/annotated-transformer)，对比本实现省略了哪些工程细节；
- 继续到 [02 ResNet](../../../../case-library/01-vision-backbones/42-resnet/README.md)；课程导航见 [课程总览](../../../../README.md)。
