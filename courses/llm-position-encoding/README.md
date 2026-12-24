# L2 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE

> L · LLM 基础　｜　必修　｜　主论文：**RoFormer: Enhanced Transformer with Rotary Position Embedding**

> **提示**：课程 12-qwen2-vl 的 M-RoPE 与 39-qwen2.5-omni 的 TMRoPE 会复用本课实现。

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

位置编码决定模型能否处理长度外推、图像二维位置和视频时间位置。后面 Qwen2-VL 的 M-RoPE、Qwen2.5-Omni 的 TMRoPE 都是 RoPE 的多轴扩展；不懂 RoPE 就只能背名词。

## 原始论文

- **标题**：RoFormer: Enhanced Transformer with Rotary Position Embedding
- **作者**：Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, Yunfeng Liu
- **发表**：arXiv 论文（Neurocomputing 2024）（2021）
- **arXiv**：[abs/2104.09864](https://arxiv.org/abs/2104.09864)
- **PDF**：[arxiv.org/pdf/2104.09864](https://arxiv.org/pdf/2104.09864)

## 扩展论文

- [ALiBi: Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation (2108.12409)](https://arxiv.org/abs/2108.12409)
- [Self-Attention with Relative Position Representations (1803.02155)](https://arxiv.org/abs/1803.02155)
- [The Impact of Positional Encoding on Length Generalization in Transformers (2305.19466)](https://arxiv.org/abs/2305.19466)
- [Extending Context Window of Large Language Models via Positional Interpolation (2306.15595)](https://arxiv.org/abs/2306.15595)
- [YaRN: Efficient Context Window Extension of Large Language Models (2309.00071)](https://arxiv.org/abs/2309.00071)

## 官方资源

- [RoFormer 项目](https://github.com/ZhuiyiTechnology/roformer)
- [Hugging Face Transformers：Llama 模型文档](https://huggingface.co/docs/transformers/model_doc/llama)

## 学习仓库与补充资料

- [rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch)
- [Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [The Annotated Transformer](https://github.com/harvardnlp/annotated-transformer)

## 读完要能回答

1. 正弦位置编码为什么能让相对位移表示为线性变换？
2. 可学习绝对位置编码的长度外推问题是什么？
3. RoPE 为什么只旋转 Q/K，不旋转 V？旋转如何改变 attention 内积？
4. ALiBi 和 RoPE 在长度外推上的假设与做法有什么不同？
5. NoPE 为什么在部分 decoder-only 模型里仍然有效？
6. RoPE 的 base、频率、NTK 缩放、YaRN 和位置插值分别在改什么？
7. M-RoPE 的 (t,h,w) 三轴如何从一维 RoPE 扩展而来？

## 机制实验（本地可跑）

实现并比较 sinusoidal、learned、relative bias、RoPE、ALiBi、NoPE 六种位置编码；在一个小型 decoder-only 模型上训练长度 64、测试长度 128/256，记录 loss 和 attention 模式；手写 RoPE 的 rotate_half 与频率缩放并做单元测试。

## 真实任务（作品集）

在真实 Llama/Qwen 模型里定位 RoPE 的 cos/sin cache 和 Q/K 旋转位置；用 4k→8k 的扩展示例比较 positional interpolation 与 YaRN 的效果和显存。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：LLM 组件：Tokenizer、归一化、激活与解码](../llm-foundations/README.md) · [下一站：优化器、学习率与训练工程 →](../llm-training-optimizers/README.md)
