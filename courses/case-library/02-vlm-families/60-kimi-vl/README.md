# 60 · Kimi-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Kimi-VL Technical Report**

> **提示**：Kimi-VL-A3B 总参数量约 16B、激活约 2.8B；在 32GB 5090 上建议量化推理，不要直接跑 BF16 全量版本。

## 先修

无

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

Kimi-VL 以 MoE、长上下文和 Agent 能力为特色，展示了高效激活参数路线的另一种 VLM 设计。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

Kimi-VL 是一个**原生分辨率 + MoE 语言模型 + 长上下文 + Agent 能力**的 VLM（课程口径：Kimi-VL-A3B 总参数约 16B、每 token 激活约 2.8B）。它的视觉塔 MoonViT 不把图片 resize 到固定方形，而是用 **2D RoPE** 给每个 patch 注入行列位置，让 attention 直接感知二维空间；语言侧再用 MoE 以较少激活参数运行。

本课聚焦 MoonViT 的 2D RoPE：为什么原生分辨率需要它、它和 1D RoPE/固定位置表有什么区别、在小卷积 Transformer 上怎样实现并在两种分辨率上训练同一个模型。MoE 路由已在第 59 课 Experiment 里做过，这里不再重复。

## 2. 前置知识

- **1D RoPE**：把 head 维度两两配对，对位置 `m` 的第 `i` 对使用角度 `m·θ_i`，其中 `θ_i = base^{-2i/d}`；对 Q/K 的每对分量做二维旋转 `[x0,x1] → [x0 cosφ - x1 sinφ, x0 sinφ + x1 cosφ]`。旋转保持向量模长，内积 `q_m^T k_n` 只依赖相对位移 `m-n`。
- **ViT patch embedding**：4×4 卷积 stride 4，`32×32` 得到 8×8=64 token，`24×32` 得到 6×8=48 token。
- **注意力**：`Q [B,H,N,d_head]`、`K [B,H,N,d_head]`，分数 `QK^T/√d_head` 为 `[B,H,N,N]`。
- **head 维度拆分**：当位置是二维 `(row, col)` 时，把一个 head 的 `d_head` 分成两部分：一部分旋转行位置，一部分旋转列位置。

## 3. 核心概念与公式

**2D RoPE。** 每个 token 在 patch 网格上的坐标为 `(r, c)`。把每个 head 的维度拆成两半：

```
行标：用位置 r 给前半维做 RoPE，角度 φ_row,i = r · θ_i
列标：用位置 c 给后半维做 RoPE，角度 φ_col,j = c · θ_j
```

也就是分别用 `r`、`c` 去旋转 Q/K 的不同维度段。于是 `q_(r,c)^T k_(r',c')` 依赖的是 `(r-r', c-c')` 两个相对偏移，而不是绝对坐标，也不需要长度受限的可学习位置表——任意 $H\times W$ 的图像都能直接得到行列坐标。

**和 2D sincos 绝对位置编码的区别。** 第 59 课的 `sincos_2d` 是把位置编码**加**到输入特征上，属于绝对位置；2D RoPE 是在 attention 里**旋转 Q/K**，使内积自然携带相对位置。RoPE 不增加参数、不依赖固定长度，且在长度/分辨率变化时更平滑。另一种常见做法是交错（interleaved）而不是分段（split-half）分配行/列维度，本质都是让不同维度轴使用不同坐标。

**为什么只旋转 Q/K。** Q/K 决定注意力分数；对 Q/K 旋转后 `q·k` 携带相对位置信息，同时对 V 不做旋转以保持内容传递。旋转是正交变换，不改变 token 表达的动态范围，训练更稳定。

**计算代价。** 原生分辨率让 token 数 `N=(H/p)(W/p)` 随图像变化，attention 仍是 `O(N²)`。2D RoPE 解决的是“位置怎么编码”，不是“token 太多怎么办”；后者要靠分辨率预算、切块/ pooling、长上下文训练等工程手段。

## 4. 模型结构与算法流程

本课的最小模型：

```text
输入 [B,3,H,W]
  → PatchEmbed(4×4)             # 32×32 → 8×8=64 token；24×32 → 6×8=48 token
  → 从 h×w 网格构造每个 token 的 (row, col)
  → RoPE2DAttention：Q/K 的行段用 row 旋转、列段用 col 旋转
  → RoPE2DBlock × 2（注意力 + FFN 残差）
  → mean pooling → Linear(64,10)
```

配置：`d_model=64`、`n_heads=4`、2 层，`head_dim=16`，行/列各分 8 维；参数量 70,858。`impl/core.py` 的符号依次是 `PatchEmbed`、`RoPE2D`（含 `_rotate_axis`）、`RoPE2DAttention`、`RoPE2DBlock`、`MiniKimiVL`。

真实 Kimi-VL：MoonViT 用原生分辨率和 2D RoPE 编码图像，通过 projector 接到 MoE 语言模型（A3B 口径：总参数约 16B、激活约 2.8B）；长上下文把多图/视频 token 与文本交错拼成长序列，并通过后训练获得 Agent 能力。

## 5. 训练目标与推理流程

本课数据用 `data/cifar10_tiny.pt`（2048 train / 512 test），同一个模型分别在 $32\times32$（64 token）和 $24\times32$（48 token）上训练，AdamW `lr=2e-3`、`weight_decay=1e-4`、batch 64、10 epochs，损失为交叉熵。`impl/results.md` 的实际结果：`acc32=0.3965`、`acc24x32=0.4277`，约 19.75s。两种分辨率下的准确率接近，说明固定的参数集 + 2D RoPE 能处理不同网格大小；差异不要过度解读。

真实流程（读技术报告时按此顺序）：大规模多模态预训练 → 视觉-语言指令微调 → 长上下文/Agent 相关后训练与评测。在 32GB 的 5090 上，README 建议用 4-bit 量化或官方支持的推理框架（不要直接加载 BF16 的完整权重）；长上下文推理时 KV cache 和视觉 token 都会线性/平方级地吃显存。

## 6. 关键设计取舍与常见误区

- **为什么不用固定位置表**：可学习绝对位置表的长度是训练时写死的，原生分辨率会出现训练长度之外的网格；2D RoPE 不需要固定表。
- **2D RoPE vs 1D RoPE**：把二维 patch 网格展平成一维再用 1D RoPE，会丢掉“行/列两个方向”的几何；分段 2D RoPE 让 attention 同时知道行列差。
- **行/列维度分配**：head_dim 需要为 2 的倍数并拆成两段；分配不是唯一正确方案（还有交错式），但训练/推理必须一致。
- **RoPE 不解决 token 爆炸**：高分辨率图像 token 多，`O(N²)` 仍是瓶颈；原生分辨率的收益要在分辨率、token 预算、延迟之间权衡。
- **MoE 总参数 vs 激活参数**：Kimi-VL-A3B 约 16B 总参数、约 2.8B 激活（课程口径），不要把这当作“16B 都要算”。
- **toy 实验范围**：本课 70,858 参数、CIFAR-10 子集上的 accuracy 只验证 2D RoPE 的形状和可训练性；没有实现 MoE、长上下文和 Agent，不能当作 Kimi-VL 性能复现。
- **量化与显存**：真实模型在 32GB 卡上需要量化/裁剪；吞吐和显存记录要和输入 token 数一起报告。

## 7. 与本课机制实验的对应

`impl/core.py`：`PatchEmbed` 把图像变成 token；`RoPE2D` 根据网格坐标生成行/列旋转角并对 Q/K 分段旋转；`RoPE2DAttention` 计算多头注意力；`RoPE2DBlock` 组装注意力 + FFN 残差；`MiniKimiVL` 输出分类 logits。`impl/run.py` 分别在 64 token 和 48 token 输入下训练并打印 loss/accuracy。

对照结果文件：`impl/results.md` 记录了设备、参数量（70,858）、RoPE 配置（head_dim=16，行/列各 8 维）、优化器设置和实际输出（`acc32=0.3965`、`acc24x32=0.4277`）。读实验时把 `RoPE2D` 里的旋转角度与第 59 课 `sincos_2d` 的位置编码对比，就能看出“加绝对位置”和“旋转 Q/K 携带相对位置”的差别。

## 8. 自测与论文阅读提示

回答课程 README 的 5 个问题：

1. MoonViT 支持原生分辨率：动态 patch 网格 + 2D RoPE 给每个 patch 注入 `(row, col)` 位置，无需固定长度位置表；
2. 语言侧 MoE 激活 2.8B：每个 token 只走 top-k 专家，总参数量更大但每 token 计算远小于全参数；
3. 长上下文多图/视频：图像帧 token 与文本 token 交错拼接，靠长序列训练与位置编码处理；
4. Agent 能力评测：参考文献中关于 Agent/工具使用的任务与指标（具体见论文实验部分）；
5. 效率/长上下文/推理的取舍：MoE 降低激活计算，但视觉 token 数随分辨率增长；长上下文增加显存与延迟。

阅读顺序：摘要/引言 → MoonViT 与 2D RoPE 细节 → MoE 语言侧 → 长上下文与训练流程 → Agent 评测与消融 → 局限。官方仓库与模型卡（Kimi-VL-A3B-Instruct）有使用示例和量化加载说明；先跑通本课的 2D RoPE 机制，再读真实模型的效果对比。

## 原始论文

- **标题**：Kimi-VL Technical Report
- **作者**：Kimi Team（Moonshot AI）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2504.07491](https://arxiv.org/abs/2504.07491)
- **PDF**：[arxiv.org/pdf/2504.07491](https://arxiv.org/pdf/2504.07491)

## 官方资源

- [官方代码（MoonshotAI/Kimi-VL）](https://github.com/MoonshotAI/Kimi-VL)
- [官方权重（Kimi-VL-A3B-Instruct）](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)

## 学习仓库与补充资料

- [Kimi-VL 官方 README](https://github.com/MoonshotAI/Kimi-VL)
- [Kimi-VL 官方模型卡](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)

## 读完要能回答

1. Kimi-VL 的 MoonViT 如何支持原生分辨率输入？
2. MoE 语言侧激活 2.8B 参数意味着什么？
3. 长上下文多图/视频理解如何实现？
4. Kimi-VL 的 Agent 能力在论文中如何评测？
5. 效率、长上下文和推理能力之间的取舍是什么？

## 机制实验（本地可跑）

在 5090 上用 4-bit 量化或官方支持的推理框架运行 Kimi-VL-A3B-Instruct；测试长文档、多图和 Agent 任务。记录吞吐、显存和是否触发 OOM。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：59 · Seed1.5-VL](../59-seed1.5-vl/README.md) · [下一站：61 · ImageBind →](../../03-methods/61-imagebind/README.md)
