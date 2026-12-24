# VQ-VAE、离散 token 与自回归视觉生成 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`24`
- 阶段/性质：G · 生成模型（选修） / elective
- 先修：23 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance、07 · ViT
- 主论文：**Neural Discrete Representation Learning**（2017）

## 1. 一句话目标

VQ-VAE/VQGAN 把图像压缩成离散视觉 token，是 DALL-E、MaskGIT、Janus 等“像语言一样生成图像”的基础。你需要理解 codebook、straight-through、commitment loss、codebook collapse，以及 tokenizer 与自回归模型的分工。

## 2. 这节的机制实验做什么

从零实现一个向量量化器（距离计算、最近邻、STE、commitment loss、EMA 更新），接到小卷积 autoencoder 上训练 CIFAR-10 子集；报告重建 MSE、codebook 使用率、perplexity 和坏样本。再在离散 code 序列上训练一个小型自回归或掩码预测器，展示“先 tokenizer 再生成器”的两阶段流程。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `load_cifar_tiny`：从仓库 data/ 读取 2048 张 32x32 图并归一化到 [-1,1]，不联网、不下载。
- `nearest_code`：返回每个向量最近的码索引和完整距离矩阵。
- `codebook_stats`：统计使用率、perplexity 与死码比例。
- `VectorQuantizer`：最近邻查表、STE 直通、commitment 损失；可选 EMA 码本与死码重置。
- `VQAutoEncoder`：16x16 图像 -> 4x4 code 网格 -> 16x16 重建。
- `encode_codes`：把图像编码并量化为扁平 code 序列 (N,H*W)。
- `CodeLM`：token embedding + 因果 Transformer，预测下一个 code。
- `bigram_baseline`：用训练集转移计数（拉普拉斯平滑）预测下一个 code。
- `total_params`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\01-generation\24-vq-autoregressive-generation\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. VQ-VAE 的 encoder、codebook、decoder 各自输出什么？
2. straight-through estimator 怎样反传离散量化？
3. commitment loss 防止什么？codebook loss 和监督重建 loss 如何配比？
4. codebook collapse 是什么？EMA codebook、dead code 重置和正则如何缓解？
5. 离散视觉 token 如何变成自回归/掩码生成问题？
6. VQGAN 的感知损失和对抗损失为什么改善重建的视觉细节？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
