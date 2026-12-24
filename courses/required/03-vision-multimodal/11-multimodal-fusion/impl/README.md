# 多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`11`
- 阶段/性质：M1 · 视觉与跨模态基础 / required
- 先修：09 · CLIP
- 主论文：**Perceiver: General Perception with Iterative Attention**（2021）

## 1. 一句话目标

多模态模型的核心设计之一是“模态在哪里融合”：早融合（token 拼接）、晚融合（各自编码后比较）还是交叉注意力/潜变量瓶颈。Perceiver 用少量 latent token 统一处理不同长度和模态的输入，是理解 Flamingo/Perceiver Resampler 的桥梁。

## 2. 这节的机制实验做什么

实现一个 Perceiver IO 最小块：输入两种模态序列（如图像 patch 和文本 token），用可学习 latent queries 做 cross-attention 再 self-attention，比较 latent 数量对参数量、感受野和输出质量的影响。在合成多模态分类任务上对比 concat early fusion、late fusion 与 latent bottleneck。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `MultiheadAttention`：见代码中的行注释
- `ModalityEmbedder`：见代码中的行注释
- `TokenSelfAttentionBlock`：见代码中的行注释
- `EarlyFusion`：见代码中的行注释
- `LateFusion`：见代码中的行注释
- `PerceiverBlock`：见代码中的行注释
- `LatentBottleneckFusion`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\03-vision-multimodal\11-multimodal-fusion\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 早融合、晚融合、co-attention、cross-attention 在计算量和信息交互上的取舍是什么？
2. Perceiver 的 latent array 为什么能处理任意模态和任意输入长度？
3. cross-attention 中 query 数量远小于 key/value 数量时，瓶颈在哪里？
4. Flamingo 的 Perceiver Resampler 和 gated cross-attention 为什么可以冻结 LLM？
5. 多模态融合中的 modal dropout / aligned modality dropout 解决什么问题？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
