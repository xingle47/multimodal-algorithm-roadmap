# Transformer 最小实现运行结果

## 运行环境

- 项目：`E:\proj\llm`
- 虚拟环境：`.venv`，复用宿主机已经验证过的 CUDA PyTorch（`--system-site-packages`，避免重复下载 3GB 的 torch 轮子）
- Python：3.13.3
- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090（32GB，compute capability 12.0）
- 数据：`data/tinyshakespeare.txt`，Tiny Shakespeare 前 80,000 字符
- 任务：字符级 next-token prediction
- 配置：`B=32, T=64, C=128, H=4, layers=2, dropout=0, steps=500, AdamW(lr=3e-3)`

## 复现命令

```bash
.venv\Scripts\python courses\required\02-llm-basics\02-transformer\impl\run.py
```

## 实际输出

```text
device=cuda
chars=80000 vocab_size=61 params=411,648
batch x=(32, 64) y=(32, 64)
logits=(32, 64, 61)
step=0000 loss=4.3278
step=0050 loss=2.3795
step=0100 loss=2.1348
step=0150 loss=2.0226
step=0200 loss=1.9109
step=0250 loss=1.7901
step=0300 loss=1.6500
step=0350 loss=1.5730
step=0400 loss=1.6539
step=0450 loss=1.5608
step=0499 loss=1.6123
val_loss=1.7234
--- sample ---
To be the plepsear mantly.

MARCIUS:
Caius Marcius is teales.

CORIOLANUS:
The best and of mee all prot you barm,
My stay beseer since home a speak hoses with this sileves
Corn our spole his knowly ourse of that pasick acctale
Worsce, lett iknd 
```

## 验证了什么

- `x` 和 `y` 的形状是 `(32, 64)`，说明窗口采样正确。
- logits 形状是 `(32, 64, 61)`，说明 token embedding、位置编码、注意力、FFN 和输出头的数据流全部连通。
- 训练 loss 从 `4.3278` 下降到约 `1.56–1.61`；验证 loss 为 `1.7234`。
- `generate` 能自回归地生成 240 个字符，说明因果 mask、采样和序列拼接可用。
- 参数量 411,648，能在 5090 上快速完成可行性实验。

## 结果如何解释

模型学到了：

- 英文字符频率和常见拼写片段；
- 人名/角色名的大写格式（如 `MARCIUS:`、`CORIOLANUS:`）；
- 对话体的换行和结构模式。

模型还没有学到：

- 稳定的语法和语义；
- 长程一致性；
- 真正的知识。

这并不是实现错误，而是小模型、80k 字符、500 步训练的正常结果。此实验的目标是验证 **Transformer 核心数据流、梯度传播和小规模训练可行性**，不是训练一个可用的语言模型。

## 复现边界

- 这是 decoder-only 教学实现，不含原始论文的 encoder-decoder 交叉注意力。
- 未实现论文中的 warmup、label smoothing、beam search 和完整 BPE/词级 tokenizer。
- 每个随机 batch 的 loss 会有波动，应看趋势而不是单个 step。
- `val_loss` 使用 20 个随机验证 batch 平均，不是完整验证集 perplexity。
