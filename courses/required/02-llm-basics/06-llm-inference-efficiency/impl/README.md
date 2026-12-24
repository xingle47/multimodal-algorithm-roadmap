# LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`06`
- 阶段/性质：L · LLM 基础 / required
- 先修：03 · LLM 组件：Tokenizer、归一化、激活与解码
- 主论文：**Fast Transformer Decoding: One Write-Head is All You Need**（2019）

## 1. 一句话目标

VLM 的视觉 token 会把上下文拉长，推理成本往往才是算法落地的瓶颈。你要能计算 KV cache、理解 MQA/GQA、知道 FlashAttention 和量化改变了什么、以及 MoE 为什么能省算力。

## 2. 这节的机制实验做什么

用一个小 decoder-only Transformer 实现增量 KV cache、MHA→MQA→GQA 的切换和 attention 计算；基准测试 batch=1/4 下每 token 延迟与显存随序列长度的变化。实现一个 INT8 动态权重量化版本，报告困惑度和速度差异，并解释哪些差异来自 kernel。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `GPTConfig`：见代码中的行注释
- `RMSNorm`：见代码中的行注释
- `repeat_kv`：见代码中的行注释
- `scaled_dot_product_attention`：见代码中的行注释
- `Attention`：见代码中的行注释
- `MLP`：见代码中的行注释
- `Block`：见代码中的行注释
- `TinyGPT`：见代码中的行注释
- `incremental_logits`：见代码中的行注释
- `kv_cache_bytes`：见代码中的行注释
- `measured_cache_bytes`：见代码中的行注释
- `quantize_weight_per_channel`：见代码中的行注释
- `fake_quantize_model`：见代码中的行注释
- `count_parameters`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\02-llm-basics\06-llm-inference-efficiency\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 为什么 decode 阶段主要受内存带宽限制？KV cache 的显存公式是什么？
2. MQA 和 GQA 各让多少个 query head 共享一个 K/V head？效果和速度怎么权衡？
3. FlashAttention 是近似算法吗？它优化了什么（IO、显存、还是 FLOPs）？
4. PagedAttention 如何减少 KV cache 碎片？
5. GPTQ、AWQ、INT8、4bit 量化分别在量化权重还是激活？误差从哪里来？
6. 推测解码为什么能保持输出分布（或近似保持）？
7. MoE 的 router、负载均衡损失和激活参数量如何理解？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
