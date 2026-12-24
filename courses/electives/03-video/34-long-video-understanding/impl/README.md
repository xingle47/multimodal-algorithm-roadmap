# 长视频理解：视觉 token 压缩、时间定位与长上下文 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`34`
- 阶段/性质：V · 视频（选修） / elective
- 先修：32 · 视频时序建模：Tubelet、时空 Attention、VideoMAE、15 · LLaVA
- 主论文：**LongVILA: Scaling Long-Context Visual Language Models for Long Videos**（2024）

## 1. 一句话目标

长视频的根本矛盾是：想看得更全就要更多帧，更多帧就产生更多视觉 token，最终撞上上下文和显存。长视频算法就是围绕采样、token 压缩、时序位置、memory 和评测的一揽子设计。

## 2. 这节的机制实验做什么

实现视频 token 压缩器：均匀采样 vs 关键帧、空间 pooling、时间池化、query/Perceiver 压缩；做一个合成的长视频 QA 数据集（隐藏目标/时间顺序/首尾事件），比较不同 token 预算下的准确率、显存和延迟。实现 streaming memory 的简单摘要更新。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `make_qa_dataset`：返回视频 (N,T,H,W)、任务 (N,)、两个问题参数 (N,)、答案 (N,)。
- `sinusoidal_positions`：返回 (length,dim) 的 sin/cos 位置编码。
- `AttentionBlock`：多头自注意力 + 前馈网络，输入输出均为 (B,N,D)。
- `FrameEncoder`：8x8 单通道帧经 4x4 卷积得到 2x2=4 个 patch token。
- `uniform_tokens`：从 T 帧均匀取 budget//P 帧，每帧保留 P 个 patch token，返回 (B,budget,D)。
- `keyframe_tokens`：按帧能量取 top-k 帧（toy 关键帧检测），返回 (B,budget,D)。
- `spatial_pool_tokens`：每帧 P 个 patch 平均成 1 个 token，均匀取 budget 帧，返回 (B,budget,D)。
- `temporal_pool_tokens`：把全部 T 帧分成 budget//P 组，组内平均，返回 (B,budget,D)。
- `PerceiverCompressor`：budget 个可学习 query 对全部视觉 token 做一次交叉注意力。
- `VideoQAModel`：帧编码 + 指定 token 压缩器 + 问题 token 前置的 Transformer 阅读器。
- `StreamingMemory`：固定数量 memory 槽位，对每个新块做交叉注意力读入并用门控更新。
- `StreamingQAModel`：把长视频分块送入 memory 更新，最后用固定槽位回答 QA。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\03-video\34-long-video-understanding\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 长视频的视觉 token 数由哪些变量决定？如何估算显存和上下文长度？
2. 帧采样、token pooling、query-based compression 分别丢失什么信息？
3. 为什么“找一帧里的物体”和“跨长时间比较/因果”需要不同的 token 预算？
4. 时间位置编码/绝对时间 token 如何表示长视频中的时间？
5. 长上下文评测为什么要包含 needle-in-video、时序定位、因果推理和全局摘要？
6. 长视频 token 压缩后，怎样判断是“没看到”还是“看到了但没推理出来”？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
