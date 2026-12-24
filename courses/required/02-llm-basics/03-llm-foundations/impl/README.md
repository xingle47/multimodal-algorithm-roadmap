# LLM 组件：Tokenizer、归一化、激活与解码 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`03`
- 阶段/性质：L · LLM 基础 / required
- 先修：01 · 基础诊断（数学·PyTorch·评测）
- 主论文：**LLaMA: Open and Efficient Foundation Language Models**（2023）

## 1. 一句话目标

现代 VLM 的语言塔不是“黑盒 Transformer”。你需要知道 tokenizer 怎样切词、RMSNorm/SwiGLU/残差如何工作、词表与输出层如何共享，以及解码时 temperature/top-k/top-p 如何改变输出。

## 2. 这节的机制实验做什么

在 impl/ 中从零实现 BPE 的合并过程、RMSNorm、SwiGLU FFN、一个因果 self-attention block 和 top-k/top-p 采样；用 Tiny Shakespeare 训练一个 1-2M 参数的小模型，对比 AdamW 下 LayerNorm+SwiGLU 与基础 FFN 的 loss 和参数量。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `bpe_pretokenize`：把文本切成单词/数字/空白/标点，保证编码可逆。
- `bpe_train`：在预切词后的词频上反复合并最高频相邻符号对，返回合并表与词表。
- `bpe_encode`：对每个预切词依次应用合并规则，返回符号序列。
- `bpe_decode`：把符号序列还原成文本（符号本身就是字符串）。
- `RMSNorm`：x * rsqrt(mean(x^2) + eps) * weight，不减均值。
- `SwiGLU`：SwiGLU(x) = w2(silu(w1 x) * w3 x)，三个矩阵、无偏置。
- `ReLUFFN`：ReLU FFN(x) = w2(relu(w1 x))，只有两个矩阵。
- `CausalSelfAttention`：多头自注意力 + 下三角因果 mask，返回输出与注意力权重。
- `Block`：x = x + attn(norm1(x)); x = x + ffn(norm2(x))，残差直连。
- `TinyLM`：字符级 tokenizer + 可学习位置编码 + Pre-LN block + 共享 lm_head。
- `sampling_probs`：对一维 logits 应用 temperature / top-k / top-p 过滤，返回概率分布。
- `sample_token`：按给定概率分布采样一个词表下标。
- `generate`：给定 batch=1 的 prompt，逐 token 生成并返回完整序列。
- `total_params`：返回模型参数总量。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\02-llm-basics\03-llm-foundations\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. BPE、WordPiece、SentencePiece Unigram 在切词和词表构建上有什么不同？
2. LayerNorm 和 RMSNorm 的区别是什么？Pre-LN 为什么训练更深？
3. SwiGLU 相比 ReLU/GELU FFN 多参数在哪里，为什么常用？
4. 输入 embedding 和输出 lm_head 为什么要/不要共享权重？
5. temperature、top-k、top-p 分别怎样改变概率分布？
6. 特殊 token（BOS/EOS/PAD/图像 token）怎样进入 tokenizer 和 embedding？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
