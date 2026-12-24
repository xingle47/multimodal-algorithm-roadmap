# 视觉自监督：对比学习与掩码建模 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`08`
- 阶段/性质：M1 · 视觉与跨模态基础 / required
- 先修：07 · ViT
- 主论文：**A Simple Framework for Contrastive Learning of Visual Representations**（2020）

## 1. 一句话目标

CLIP 不是从零发明的“图文对齐”。它之前有 SimCLR/MoCo 的对比学习、MAE/BEiT 的掩码建模和 DINO 的自蒸馏。理解这些目标，才能判断一个视觉编码器为什么好、数据效率为什么高。

## 2. 这节的机制实验做什么

实现 NT-Xent、InfoNCE 和简单的两视图增强（随机裁剪/翻转/颜色抖动）；在 CIFAR-10 子集上训练一个小 CNN，做线性 probe 对比 supervised 基线；再实现 MAE 的 patch 随机 mask 和重建 loss，检查 mask ratio 对重建损失的影响。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `augment`：见代码中的行注释
- `two_views`：见代码中的行注释
- `nt_xent_loss`：见代码中的行注释
- `info_nce_loss`：见代码中的行注释
- `SmallCNN`：见代码中的行注释
- `ProjectionHead`：见代码中的行注释
- `extract_features`：见代码中的行注释
- `fit_linear_probe`：见代码中的行注释
- `patchify`：见代码中的行注释
- `random_visible_indices`：见代码中的行注释
- `PatchMAE`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\03-vision-multimodal\08-self-supervised-vision\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. NT-Xent loss 为什么用同一张图的两个增强视图作为正样本？temperature 控制什么？
2. MoCo 的 momentum encoder 和队列在解决什么问题？为什么不能只用普通负样本？
3. MAE 为什么 mask 比例很高（如 75%）还只编码可见 patch？
4. DINO 的 teacher-student 自蒸馏为什么能学到语义结构？
5. BEiT 的离散视觉 token 是怎么来的？和 CLIP 的连续特征有什么不同？
6. 这些自监督方法怎样影响 VLM 的视觉编码器迁移性？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
