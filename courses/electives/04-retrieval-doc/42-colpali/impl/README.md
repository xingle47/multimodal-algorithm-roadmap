# ColPali 最小实现：MaxSim late interaction 文档检索

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> ColPali 不先做 OCR，而是把文档页当图像编码成多向量 patch 表示，再用 MaxSim late interaction 做检索。本课用 CIFAR-10 图像当作小文档页，实现多向量 query/document 编码和对称 MaxSim 训练。

## 1. 一句话理解

一个文档页不压成单个向量，而是保留 64 个 patch 向量；一个 query 也保留 5 个词 token 向量。检索分数是：每个 query token 在 64 个 patch 中取最大相似度，再对所有 query token 求和。

## 2. 数据流

```text
文档图像 (B,3,32,32)
  → Conv2d(kernel=4,stride=4) → 64 patch token
  → + patch 位置 → Transformer × 1 → LayerNorm
  → 每个 patch 独立 L2 归一化 → doc (B,64,64)

query prompt "a photo of a {class}"
  → 5 个词 token embedding + query 位置 → LayerNorm
  → 每个 token 独立 L2 归一化 → query (B,5,64)

MaxSim: for each query token l: max over document patch n of dot(q_l, d_n)
score = sum_l max_n q_l·d_n
```

## 3. 为什么用多向量

- 单向量把整页压成一个点，容易丢失细粒度关键词/版面位置；
- 多向量为每个 query token 保留独立的匹配位置，能表达每个词在页面不同 patch 上的最大响应；
- 代价是多向量索引和 MaxSim 计算远大于单向量。

## 4. 核心函数

### 4.1 `DocumentEncoder`

4×4 patch embedding 得到 64 个 token；加位置后过一层 Transformer；每个 token 单独 L2 归一化。

### 4.2 `QueryEncoder`

5 个词 token 的 embedding + 位置编码，每个 token 单独 L2 归一化。

### 4.3 `MiniColPali.maxsim`

`einsum('qld,knd->qkln')` 计算所有 query token 与全部文档 patch 的相似度，沿 patch 维取 max，再沿 query token 维求和。

## 5. 训练与评测

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test；图像做标准化。
- query：10 条固定词级 prompt `["a","photo","of","a",class]`，每 query 5 个词 token。
- 训练：500 steps，每步每类抽一张图（10 张文档图），Loss 为对称交叉熵。
- 模型：42,113 参数。
- 评测：用全部 512 张测试图作文档，10 条 query 作 query，分数矩阵 `(10,512)`。

| 方法 | query→doc R@1 | doc→query R@1 |
|---|---:|---:|
| MaxSim late interaction | **0.3000** | **0.2871** |
| mean-pool 单向量基线 | 0.3000 | 0.1465 |

- 存储：late 文档向量 `512×64=32768` 个，query 向量 `10×5=50` 个；单向量只存 512 + 10 个。
- 最终 loss 约 1.64；训练尚未充分收敛。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- MaxSim 的 doc→query R@1 明显高于 mean-pool 基线（28.71% vs 14.65%），说明保留 patch 多向量能保留细粒度匹配能力；
- query→doc 指标受多张同类图影响，top-1 落在正确类别即算命中，两种方法都为 30%；
- 本课最大相似度检索是在 512 张图、10 条短 query 上的玩具测试，不能代表大规模文档检索性能；
- mean-pool 基线是同一套训练后表征的 post-hoc 比较，不是单独训练的强基线。

## 7. 与官方实现的差异

- 官方 ColPali 使用真实文档页、视觉语言 backbone、大规模图文对和训练数据；
- 本课把 CIFAR 图像当作文档页，query 是词级短 prompt，不是 OCR 后的真实检索 query；
- 没有实现真实文档 PDF 渲染、ColBERT 多向量索引或近似最近邻；
- 但保留了“多向量 patch + query token + MaxSim”的核心数据流。

本地官方代码：`courses/electives/04-retrieval-doc/42-colpali/code/colpali/`；项目：<https://github.com/illuin-tech/colpali>。

## 8. 自测问题

1. ColPali 为什么不先做 OCR？
2. MaxSim 中 max 和 sum 分别作用在哪一维？
3. 多向量检索比单向量多多少存储和计算开销？
4. 为什么 query token 要独立归一化？
5. 如何训练 ColPali 的对称检索目标？
6. 在 RAG 系统中 ColPali 更适合放在哪一段？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\04-retrieval-doc\42-colpali\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Qwen2.5-Omni](../../../02-audio/36-qwen2.5-omni/README.md) · [下一课 Video-LLaVA](../../../03-video/39-video-llava/README.md)。
