# 多模态数据工程：过滤、去重、配比与许可 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`20`
- 阶段/性质：M3 · 数据、评测与对齐 / required
- 先修：09 · CLIP
- 主论文：**DataComp: In search of the next generation of multimodal datasets**（2023）

## 1. 一句话目标

多模态模型的能力差距往往来自数据：噪声 caption、重复图片、分辨率不均衡、类别失衡和评测泄漏。DataComp 把“数据筛选”变成了可比较的实验，而不是凭感觉清洗。

## 2. 这节的机制实验做什么

实现一个可复现的小数据清洗流水线：根据图像尺寸/长宽比、caption 长度、CLIP 相似度分布和近似重复率过滤样本；保留每一步的保留率、分布图和错误样例。用合成/现有小数据集做“无过滤 vs 过滤”的训练消融，记录检索 R@1 和域外表现。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `make_class_centers`：返回 num_classes 个单位向量，作为合成图文语义中心。
- `make_synthetic_pairs`：生成含尺寸/长宽比/长度/失配 caption 噪声和近似重复的合成对。
- `pseudo_clip_score`：用归一化特征的余弦相似度替代真实 CLIP 分数。
- `simhash`：对每个样本的符号位打包成整数，作为近似重复桶键。
- `near_duplicate_mask`：每个哈希桶只保留第一个仍活跃的样本。
- `filter_pipeline`：依次过滤尺寸、长宽比、caption 长度、伪 CLIP 分数、近似重复。
- `DualEncoder`：把图像/文本特征投到同一单位球空间。
- `info_nce_loss`：batch 内图文互为正样本，其余为负样本。
- `train_dual_encoder`：固定初始化与步数，返回模型和 loss 轨迹。
- `make_eval_pairs`：生成与训练同类别中心、带独立内容信号且无失配的图文对。
- `retrieval_r1`：返回图找文 R@1 与平均排名。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\05-data-eval-align\20-multimodal-data\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 为什么没有人工标注的 noise caption 仍然能用于 CLIP 训练？噪声的上限在哪里？
2. CLIP score、image quality、caption quality、去重分别过滤掉了什么类型的样本？
3. 为什么去重会减少评测集泄漏，但也可能伤害长尾概念？
4. DataComp 的 track/scale 如何保证不同过滤策略的比较公平？
5. 多模态数据配比为什么会影响 OCR、图表、知识和自然图像之间的能力平衡？
6. 如何为一个小型项目设计 train/val/test 划分和许可证记录？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
