# 59 · Seed1.5-VL 知识点与原理讲解

## 1. 这课解决什么问题

真实场景里的 image 并不都是 $224\times224$ 的方图：OCR 截图很宽、文档很长、图表细密、长宽比千奇百怪。如果统一 resize 到固定尺寸，小字和细线会被压没，长宽比也被扭曲。Seed1.5-VL 的核心组合是 **原生分辨率视觉编码器 SeedViT + MoE 语言模型 + 超大规模多模态预训练**，目标是同一套模型同时处理图像、视频、GUI 和游戏。

本课只抓两个可以在 5090 上跑通的最小机制：**任意长宽比的 patch token 化**与 **每个 token 只激活 top-2 专家的 Sparse MoE**。其余部分（数据配方、规模、训练稳定性）留给论文阅读和真实任务。

## 2. 前置知识

- ViT 的 patch embedding：用 `Conv2d(in=3, out=d, kernel_size=p, stride=p)` 把 `[B,3,H,W]` 变成 `[B,d,h,w]`，其中 `h=H/p`、`w=W/p`，再展平成 `N=h·w` 个 token。
- 注意力对 token 数不敏感：`Q∈R^{N×d}`、`K∈R^{N×d}`、`QK^T∈R^{N×N}`，但位置编码必须能覆盖任意 `N`。
- Transformer block = 多头自注意力 + 前馈网络 + 残差 + 归一化；`d_model=64`、`n_heads=4` 足以验证形状。
- softmax、top-k、加权求和：MoE 的 router 本质上就是“对一组专家打分后稀疏地选几个”。

## 3. 核心概念与公式

**原生分辨率 patch 化。** 对 `H×W` 的图像，设 patch 大小 `p`，token 数

```
N = (H / p) * (W / p)
```

固定 `p` 后 `N` 随长宽比变化：`32×32` 取 `p=4` 得到 `8×8=64` 个 token；`24×32` 得到 `6×8=48` 个 token。同一套参数因此可以接受不同长度序列。代价是 attention 成本 `O(N²)`，高分辨率时 token 数会迅速膨胀。

**2D 位置编码。** 不能用长度为固定上限的可学习位置表，否则超出的分辨率没有位置可用。做法是把二维坐标 `(r,c)` 映射成 sin/cos 编码（或后面 Kimi-VL 用的 2D RoPE）。本课 `sincos_2d(height, width, d_model)` 对行、列分别取不同频率，再把两部分加到 patch 特征上，使模型既知道 token 在网格里的行，也知道列，同时不依赖固定长度表。

**Sparse MoE。** 把 FFN 替换成 `E` 个专家网络 + 一个 router：

```
r = x W_g                       # router logits，形状 [N, E]
S = TopK(r, k)                  # 每个 token 选 k 个专家
g_i = softmax(r)_i / sum_{j in S} softmax(r)_j
y = sum_{i in S} g_i E_i(x)
```

要点：总参数量约为 `E` 份专家的参数和（再加共享部分），但每个 token 只激活 `k` 份，因此**总参数量**与**每 token 激活参数量**是两个不同的量。如果所有 token 都路由到同一个专家，其它专家就“饿死”（router collapse），训练会退化；真实系统用负载均衡辅助损失、容量限制或随机路由来缓解。

## 4. 模型结构 / 算法流程与数据流

本课的最小模型：

```text
图像 [B,3,H,W]
  → PatchEmbed(4×4)          # 32×32 → 64 token；24×32 → 48 token
  → 加 2D sincos 位置编码
  → TransformerEncoderLayer × 2（d_model=64, n_heads=4）
  → SparseMoE(experts=4, top_k=2)
  → mean pooling             # [B,N,d] → [B,d]
  → Linear(64,10)            # CIFAR-10 分类
```

参数量约 137,422。注意 MoE 在每个 token 上只计算 2 个专家，所以激活计算小于 4 个专家全开。真实 Seed1.5-VL 的 SeedViT 支持真正的高分辨率任意长宽比，语言侧 MoE 每 token 只激活约 20B 参数（课程口径），并用约 3T 多模态 token 做预训练；本课只是最小的机制验证。

## 5. 训练目标与推理流程

本课用 `data/cifar10_tiny.pt`（2048 train / 512 test），AdamW `lr=2e-3`、`weight_decay=1e-4`、batch 64、10 epochs，优化目标是标准的类内交叉熵。**同一个模型**分别吃 $32\times32$（64 token）和 $24\times32$（48 token）两种输入。

`impl/results.md` 的实际输出：`acc32=0.3770`、`acc24x32=0.3906`，耗时约 23.78s。$24\times32$ 略高，但只差 1-2 个百分点，应该归因于 token 数、正则化和随机噪声的组合，不能据此得出“分辨率越低越好”。真实 Seed1.5-VL 的预训练/后训练流程也需要结合论文的技术报告来读：图像、视频、GUI、游戏数据都被转成 token 序列，用生成式目标联合训练，并配合指令微调；推理时保留原生分辨率，视觉 token 数和显存随时长宽比变化。

## 6. 关键设计取舍与常见误区

- **原生分辨率 ↔ 成本**：保留细节适合 OCR/图表，但 token 数随分辨率和长宽比增加，attention 的 `O(N²)` 与显存都会上涨；工程上需要 token 预算、动态 batching 或对超大图做切块。
- **MoE 总参数 $\ne$ 激活参数**：说“20B 参数的模型”时要先问清是总参数还是每 token 激活参数；本课 137k 参数是 toy，不能拿它推断真实模型质量。
- **router 不是 top-k 分类**：router 只决定“谁处理这个 token”，不是预测类别；top-k 的 gate 需要归一化，否则专家输出尺度会随 logits 漂移。
- **负载不均衡**：如果 router 塌缩到一个专家，MoE 的稀疏优势就没了；需要监控各专家被路由到的 token 数。
- **位置编码要匹配可变长度**：固定长度可学习位置表无法支持原生分辨率；2D sincos 与 2D RoPE 都是为了让模型在任意网格上拿到二维位置信息。
- **数据配比不可忽略**：论文里的 3T token 混合了多种模态/任务，不是简单把图片数量堆上去；读论文时要分别看数据和架构的贡献。
- **toy 指标不是论文指标**：本课的 0.38 只是 CIFAR-10 小子集上的分类准确率，既不是 Seed1.5-VL 的评测结果，也不是 OCR 性能。

## 7. 与本课机制实验的对应

`impl/core.py` 的核心符号：`sincos_2d`（行/列二维正弦位置编码）、`PatchEmbed`（$4\times4$ 卷积，支持任意 $H\times W$）、`SparseMoE`（4 专家、top-2 路由 + gate 归一化）、`MiniSeedVL`（拼起 patch → 2D 位置 → 2 层 Transformer → MoE → mean pooling → Linear）。

`impl/run.py` 打印：模型参数量、两个分辨率下的训练 epoch、loss 与准确率。看结果时重点对照两件事：① 同一个模型是否能在 64 token 和 48 token 两种输入上训练；② MoE 的 `top_k=2` 下专家是否被路由到，以及参数量/激活量差异。`impl/results.md` 里有完整的设备、seed、超参和实际输出；`acc32=0.3770`、`acc24x32=0.3906` 是这份代码真实跑出的结果。

## 8. 自测与论文阅读提示

合上文档回答课程 README 的 5 个问题：

1. SeedViT 解决任意长宽比靠的是“动态 patch 网格 + 能适配可变 token 数的位置编码”，不是把图强行缩成方图；
2. MoE 只激活约 20B 参数（课程口径）指的是每 token 只走部分专家；总参数量更大；
3. 3T tokens 的多模态数据按任务（图像、视频、GUI、游戏）配比，具体比例以技术报告为准；
4. 图像/视频/GUI/游戏被统一成 token 序列，用序列建模/生成式的目标训练；
5. 原生分辨率带来的细节收益要与 token 数、显存和延迟成本权衡。

阅读顺序建议：摘要/引言（问题与贡献）→ SeedViT 与原生分辨率处理 → MoE 语言模型 → 数据配方与 3T token 的来源 → 图像/视频/GUI/游戏实验与消融 → 局限。官方仓库目前更偏示例/API，能否拿到完整权重以仓库说明为准；先跑通本课的两个机制，再去读论文图表会顺很多。
