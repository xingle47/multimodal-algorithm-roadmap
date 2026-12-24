# L3 · 优化器、学习率与训练工程

> L · LLM 基础　｜　必修　｜　主论文：**Decoupled Weight Decay Regularization**

> **提示**：本课还覆盖 LoRA/QLoRA 的工程背景；重点是公式与训练稳定性，不要求重写 PyTorch。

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

训练不收敛、loss 爆炸、显存 OOM 往往不是模型结构问题，而是优化器、学习率、初始化、精度和显存管理问题。算法岗需要能解释并复现这些选择。

## 原始论文

- **标题**：Decoupled Weight Decay Regularization
- **作者**：Ilya Loshchilov, Frank Hutter
- **发表**：ICLR 2019（2019）
- **arXiv**：[abs/1711.05101](https://arxiv.org/abs/1711.05101)
- **PDF**：[arxiv.org/pdf/1711.05101](https://arxiv.org/pdf/1711.05101)

## 扩展论文

- [Adam: A Method for Stochastic Optimization (1412.6980)](https://arxiv.org/abs/1412.6980)
- [Adafactor: Adaptive Learning Rates with Sublinear Memory Cost (1804.04235)](https://arxiv.org/abs/1804.04235)
- [Lion: Symbolic Discovery of Optimization Algorithms (2302.06675)](https://arxiv.org/abs/2302.06675)
- [Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training (2305.14342)](https://arxiv.org/abs/2305.14342)
- [Mixed Precision Training (1710.03740)](https://arxiv.org/abs/1710.03740)
- [Training Deep Nets with Sublinear Memory Cost (1604.06174)](https://arxiv.org/abs/1604.06174)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (1910.02054)](https://arxiv.org/abs/1910.02054)
- [SGDR: Stochastic Gradient Descent with Warm Restarts (1608.03983)](https://arxiv.org/abs/1608.03983)

## 官方资源

- [PyTorch optimizer 文档](https://docs.pytorch.org/docs/stable/optim.html)
- [PyTorch AMP 文档](https://docs.pytorch.org/docs/stable/amp.html)

## 学习仓库与补充资料

- [pytorch-optimizer（多种优化器集合）](https://github.com/likyoo/pytorch_optimizer)
- [Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [Hugging Face: 训练技巧和超参搜索](https://huggingface.co/docs/transformers/training)

## 读完要能回答

1. SGD+Momentum、RMSProp、Adam、AdamW 的更新公式分别是什么？
2. Adam 的 bias correction 解决什么问题？
3. L2 正则和 weight decay 在 Adam 中为什么等价/不等价？
4. Adafactor、Adam-8bit、Lion、Sophia 分别在省什么、牺牲什么？
5. 学习率 warmup + cosine/linear decay 的动机是什么？
6. 混合精度为什么会丢失精度？grad scaler 在保护什么？
7. 梯度检查点、梯度累积和 ZeRO 各解决什么显存问题？

## 机制实验（本地可跑）

从零实现 SGD-Momentum、Adam、AdamW、Adafactor 的核心更新（不调用现成 optimizer），在小 LM 上固定初始化、数据和步数对比 loss、显存和速度；再比较有无 warmup/cosine、梯度裁剪、权重衰减和 AMP。

## 真实任务（作品集）

用 0.5B-1B 小模型做一次 LoRA 微调，分别记录 BF16、梯度累积、gradient checkpointing 下的显存峰值和吞吐；把超参、seed、日志和 OOM 诊断写入 notes.md。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE](../llm-position-encoding/README.md) · [下一站：LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE →](../llm-inference-efficiency/README.md)
