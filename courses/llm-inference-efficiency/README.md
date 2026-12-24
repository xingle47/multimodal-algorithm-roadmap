# L4 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE

> L · LLM 基础　｜　必修　｜　主论文：**Fast Transformer Decoding: One Write-Head is All You Need**

> **提示**：本机的 FlashAttention 编译依赖 CUDA 版本；若编译失败，先跑通 KV cache 和 GQA，不要卡在安装上。

## 先修

L1 · LLM 组件：Tokenizer、归一化、激活与解码

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

VLM 的视觉 token 会把上下文拉长，推理成本往往才是算法落地的瓶颈。你要能计算 KV cache、理解 MQA/GQA、知道 FlashAttention 和量化改变了什么、以及 MoE 为什么能省算力。

## 原始论文

- **标题**：Fast Transformer Decoding: One Write-Head is All You Need
- **作者**：Noam Shazeer
- **发表**：arXiv 论文（2019）
- **arXiv**：[abs/1911.02150](https://arxiv.org/abs/1911.02150)
- **PDF**：[arxiv.org/pdf/1911.02150](https://arxiv.org/pdf/1911.02150)

## 扩展论文

- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2305.13245)](https://arxiv.org/abs/2305.13245)
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2205.14135)](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning (2307.08691)](https://arxiv.org/abs/2307.08691)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention (2309.06180)](https://arxiv.org/abs/2309.06180)
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers (2210.17323)](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration (2306.00978)](https://arxiv.org/abs/2306.00978)
- [Fast Inference from Transformers via Speculative Decoding (2211.17192)](https://arxiv.org/abs/2211.17192)
- [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity (2101.03961)](https://arxiv.org/abs/2101.03961)
- [Mixtral of Experts (2401.04088)](https://arxiv.org/abs/2401.04088)

## 官方资源

- [FlashAttention](https://github.com/Dao-AILab/flash-attention)
- [vLLM](https://github.com/vllm-project/vllm)
- [Hugging Face KV cache 文档](https://huggingface.co/docs/transformers/en/kv_cache)

## 学习仓库与补充资料

- [Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Hugging Face: 量化文档](https://huggingface.co/docs/transformers/quantization)

## 读完要能回答

1. 为什么 decode 阶段主要受内存带宽限制？KV cache 的显存公式是什么？
2. MQA 和 GQA 各让多少个 query head 共享一个 K/V head？效果和速度怎么权衡？
3. FlashAttention 是近似算法吗？它优化了什么（IO、显存、还是 FLOPs）？
4. PagedAttention 如何减少 KV cache 碎片？
5. GPTQ、AWQ、INT8、4bit 量化分别在量化权重还是激活？误差从哪里来？
6. 推测解码为什么能保持输出分布（或近似保持）？
7. MoE 的 router、负载均衡损失和激活参数量如何理解？

## 机制实验（本地可跑）

用一个小 decoder-only Transformer 实现增量 KV cache、MHA→MQA→GQA 的切换和 attention 计算；基准测试 batch=1/4 下每 token 延迟与显存随序列长度的变化。实现一个 INT8 动态权重量化版本，报告困惑度和速度差异，并解释哪些差异来自 kernel。

## 真实任务（作品集）

用 vLLM 或 Transformers 部署 Qwen2.5-VL-3B/InternVL2.5-1B，测试 batch=1、4、8 和不同 max_new_tokens 下的 p95 延迟、吞吐、显存；对比 BF16 与官方量化版本。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：优化器、学习率与训练工程](../llm-training-optimizers/README.md) · [下一站：ViT →](../03-vit/README.md)
