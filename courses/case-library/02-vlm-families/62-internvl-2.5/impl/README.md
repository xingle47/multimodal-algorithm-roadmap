# InternVL 2.5 最小实现：MPO 偏好优化

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> InternVL 2.5 的主线是 Model scaling、Data scaling、Test-time scaling 和 MPO。本课聚焦 **MPO 的偏好思想**：让正确图文的分数高于错误图文。

## 1. 一句话理解

普通对比学习/分类只告诉模型“这个类是什么”。偏好优化还告诉模型“在 A 和 B 中，A 更好”。本课对每张 CIFAR 图像构造一个正确 caption 和一个错误 caption，用 pairwise preference loss 训练图文打分器。

## 2. 数据流

```text
图像 → ImageEncoder → image_vec (B,D)
正确文本 → TextEncoder → chosen_vec (B,D)
错误文本 → TextEncoder → rejected_vec (B,D)

s_chosen  = cosine(image_vec, chosen_vec)
s_rejected = cosine(image_vec, rejected_vec)

loss = -log sigmoid(beta * (s_chosen - s_rejected))
```

评估时，每张测试图与 10 个类别 prompt 计算相似度，取最高者为预测类别。

## 3. 为什么需要偏好优化

### 3.1 分类 vs 偏好

分类要求输出固定类别；偏好优化要求模型对两个候选答案进行相对比较。对 VLM 来说，这更接近“哪个回答更好”。

### 3.2 MPO 的直觉

对正确 caption，分数应高；对错误 caption，分数应低。两者差距越大，loss 越小。`beta` 控制惩罚的陡峭程度。

### 3.3 本课简化了什么

- 只使用类别 prompt 作为 chosen/rejected；
- 只用余弦相似度，没有生成式 LLM 和 reference model；
- 没有实现 test-time scaling / majority voting；
- 但保留了 pairwise preference 的核心目标。

## 4. 核心函数

### 4.1 `ImageEncoder`

三层卷积 + BN + ReLU + 全局平均池化，输出 64 维图像向量。

### 4.2 `TextEncoder`

字符 embedding + 掩码平均池化 + 两层 MLP，输出 64 维文本向量。

### 4.3 `MiniMPO.score`

对图像向量和文本向量计算余弦相似度。

### 4.4 `mpo_loss`

`-logsigmoid(beta * (chosen - rejected)).mean()`：拉大正确与错误文本的分数差。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 文本：`a photo of a {class}`，字符级 prompt。
- 模型：`MiniMPO(d_model=64)`，66,176 参数。
- 训练：500 steps，batch=32，AdamW lr=2e-3，`beta=10.0`。
- 结果：10 类匹配排名准确率从初始 0.0957 提升到 **0.3594**，耗时 3.67s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 偏好损失确实带来了 10 类匹配能力的提升（9.57% → 35.94%）。
- 这个模型很小、文本编码器简单、训练步数少，因此准确率有限。
- MPO 的作用重点是学习“相对偏好”，这与纯分类/对比训练不同；真实 InternVL 2.5 还会结合数据缩放和 test-time scaling。

## 7. 与官方实现的差异

- 官方 MPO 处理的是多模态模型生成回答的偏好，通常配合更大模型和数据；
- 本课用类文本作为 chosen/rejected，用余弦相似度代替 LLM 输出概率；
- 没有实现多尺寸模型、data scaling 和 test-time scaling；
- 评估只做 10 类匹配排名，没有做开放域生成。

本地官方代码：`courses/case-library/02-vlm-families/62-internvl-2.5/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 8. 自测问题

1. MPO 和交叉熵分类的区别是什么？
2. 为什么 chosen 和 rejected 的分数差越大，loss 越小？
3. `beta` 过大或过小会怎样？
4. 如果 rejected 是模型的真实错误回答而不是随机类，会有什么不同？
5. test-time scaling 如何提升 VLM 答案的可靠性？
6. 为什么数据质量会影响偏好优化效果？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\62-internvl-2.5\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 InternVL 1.5](../../61-internvl-1.5/README.md) · [下一课 InternVL3](../../63-internvl3/README.md)。
