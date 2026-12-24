# BLIP 最小实现：把图文匹配分支跑起来

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课实现 BLIP 的 **ITM（Image-Text Matching）分支**：文本 token 通过自注意力和交叉注意力查看图像 token，最后判断这对图文是否匹配。

## 1. 一句话理解

BLIP 要同时做三件事：ITC（对比学习）、ITM（图文匹配）和 LM（图像条件下的文本生成）。本课先实现 **ITM**，因为它集中体现了 BLIP 的关键结构：文本要能够“看”图像。

## 2. 是什么

```text
图像 (B,3,32,32)
  → ImageEncoder                   (B,64,64)  # 64 个图像 token
文本 (B,L)
  → TextEncoder + [CLS]             (B,L+1,64)
  → 文本自注意力
  → 文本→图像交叉注意力
  → [CLS] → Linear(64,1)            (B,)       # 匹配 logit
```

训练时每张图构造一个正确文本和一个错误类别文本；正样本目标为 1，负样本目标为 0，用 BCE 损失训练。

## 3. 为什么这样设计

### 3.1 为什么需要交叉注意力

CLIP 只把图像和文本各自编码成一个向量，再做点积。BLIP 的 ITM 分支进一步让文本 token 直接访问图像 token，因此可以建模更细粒度的对应关系。

### 3.2 为什么需要 [CLS] token

`[CLS]` 经过文本自注意力和交叉注意力后，能够汇聚“这段文字 + 这张图”的联合信息。最后取 `[CLS]` 位置做二分类。

### 3.3 为什么要有错误类别负样本

如果训练时只有正例，模型会把所有图文对都判为匹配。负样本让 ITM 学到“匹配”与“不匹配”的边界，这对应 BLIP 论文里的 image-text matching 任务。

### 3.4 与 BLIP 论文三目标的关系

| 目标 | 作用 | 本实现 |
|---|---|---|
| ITC | 图文向量对比学习 | 未实现 |
| ITM | 跨模态精细匹配 | **已实现** |
| LM | 条件文本生成 | 未实现 |

完整 BLIP 会把三个目标联合训练；本实验只取 ITM 这个含交叉注意力的核心分支，先把张量流跑通。

## 4. 数据流与形状

- 图像：`(B,3,32,32)`，卷积下采样到 `(B,64,8,8)`，展平成 `(B,64,64)` 的 64 个 token。
- 文本：字符级 prompt，长度最多约 24，加 `[CLS]` 后最长 25。
- `CrossModalBlock` 的文本自注意力和交叉注意力都使用 `nn.MultiheadAttention`。
- 池化：直接取 `[CLS]` 的 `(B,64)` 表示。
- 输出：`(B,)` 的匹配 logit。

## 5. 核心函数：是什么 / 为什么 / 怎么做

### 5.1 `ImageEncoder`

- **是什么**：把 32×32 图像变成 8×8 的视觉 token。
- **为什么**：交叉注意力需要一组视觉位置，而不是单个全局向量。
- **怎么做**：两层 stride-2 卷积得到 8×8，保留 64 个 token。

### 5.2 `TextEncoder`

- **是什么**：字符 embedding + 可学习位置编码 + `[CLS]`。
- **为什么**：给交叉注意力提供文本序列。
- **怎么做**：`nn.Embedding`，`padding_idx=0`；mask 里 padding 位置为 0。

### 5.3 `CrossModalBlock`

- **是什么**：文本自注意力 + 文本到图像交叉注意力 + FFN。
- **为什么**：让文字内部互相交流，再让文字查询图像。
- **怎么做**：两个 `nn.MultiheadAttention`；自注意力使用 `key_padding_mask` 屏蔽 padding。

### 5.4 `MiniBLIP.forward`

- **是什么**：计算每个图文对的匹配 logit。
- **为什么**：作为 ITM 二分类器的前端。
- **怎么做**：图像 token + 文本 token → 融合 → `[CLS]` → 线性层。

## 6. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 文本：`a photo of a {class}`，字符级，词表 21（含 padding）。
- 模型：`MiniBLIP(vocab_size=21, d_model=64, n_heads=4)`，110,273 参数。
- 训练：batch=32，每张图配一个正确类文本和一个随机错误类文本，400 steps，AdamW lr=2e-3。
- 评估：测试集每张图与 10 个类别文本分别计算匹配 logit，取最高分作为预测，算 10 类**匹配排名准确率**。
- 结果：初始 `0.1250`，最终 `0.2520`；耗时 2.64s。完整日志见 [results.md](results.md)。

## 7. 如何解释结果

- 准确率从接近随机提升到 25.2%，说明 ITM 分支确实学到了图文匹配信号。
- 25.2% 还很低，原因包括：图像编码器从零训练、文本编码器很简单、只用了 400 步、训练目标是二分类而不是 10 类检索。
- 这也正好说明：BLIP 原论文的强性能不是来自单个 ITM 分支，而是 ITC + ITM + LM 联合预训练、大规模数据和硬负样本挖掘。

## 8. 与原论文/官方实现的差异

- 原论文图像编码器是 ViT；本实现是 3 层 CNN。
- 原论文文本侧是 Transformer；本实现使用最小文本 embedding + 两层注意力。
- 只实现 ITM；ITC 和 LM 留作后续扩展。
- 没有 CapFilt 数据自举和大规模预训练。

官方源码：<https://github.com/salesforce/BLIP>；本地官方代码：`courses/required/03-vision-multimodal/12-blip/code/BLIP/`。

## 9. 自测问题

1. ITM 和 ITC 的目标有什么区别？
2. 为什么 ITM 需要交叉注意力，而 CLIP 不一定需要？
3. 这个实验为什么用 `BCEWithLogitsLoss` 而不是交叉熵？
4. 负样本如果随机到同一类别会怎样？
5. `[CLS]` 位置为什么能代表整对图文？
6. 如果加入 ITC 分支，训练和评测会怎样变化？

## 10. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\12-blip\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 CLIP](../../09-clip/README.md) · [下一课 BLIP-2](../../13-blip-2/README.md)。
