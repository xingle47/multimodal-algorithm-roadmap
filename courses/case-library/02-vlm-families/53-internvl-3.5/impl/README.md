# InternVL 3.5 最小实现：CascadeRL 的在线 RL 阶段

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> InternVL 3.5 的 CascadeRL 由 **offline RL（MPO）** 和 **online RL** 两个阶段组成。17 课已经实现过 MPO 式的离线偏好目标；本课实现 **online RL** 阶段。

## 1. 一句话理解

在线 RL 不再只学“正确标签”，而是让模型自己采样答案，根据奖励更新策略。本课用 CIFAR 分类作为 toy 任务：模型采样类别，答对得 reward=1，再用组归一化 REINFORCE 更新；同时用 KL 惩罚让它不要偏离监督 warmup 得到的参考模型。

## 2. 两阶段训练流程

```text
Stage 1: supervised warmup
  图像 → PolicyNet → logits → cross entropy
  得到初始策略和参考模型

Stage 2: online RL
  图像 → PolicyNet → 每个样本采样 G=4 个类别
  reward = 1 (正确) / 0 (错误)
  advantage = (reward - group_mean) / group_std
  loss = -mean(advantage × log_prob) - entropy_coef × entropy + kl_coef × KL(policy || reference)
```

## 3. 为什么这样设计

### 3.1 为什么需要在线采样

监督学习只优化真实标签的对数似然。在线 RL 让模型探索它自己认为可能的答案，并用奖励直接优化最终表现。

### 3.2 为什么用组归一化

10 类任务中，单次采样正确率低、奖励方差大。对同一张图采样 G 个动作，用组内均值和标准差归一化，可以降低方差。

### 3.3 为什么加 KL 正则

如果只用奖励，模型可能为了高奖励变得不稳定。KL 惩罚把策略拉向参考模型，防止偏离监督 warmup 太远。

### 3.4 为什么叫 CascadeRL

官方把 offline RL（MPO）和 online RL 串成两个阶段。本课实现的是第二阶段；17 课的 `mpo_loss` 对应第一阶段的偏好优化思想。

## 4. 核心函数

### 4.1 `PolicyNet`

小型 CNN + 线性头，输出 10 类动作 logits。

### 4.2 `grpo_loss`

- 对每个样本采样 `group_size` 个动作；
- 计算组内归一化 advantage；
- 使用 REINFORCE 目标 `-advantage * log_prob`；
- 加 entropy bonus 鼓励探索。

### 4.3 训练 run

先做 6 个 epoch 的监督 warmup，再复制一个冻结参考模型，然后做 150 步在线 RL。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`PolicyNet(d_model=64)`，57,162 参数。
- Stage 1：6 个 epoch 监督学习，test_acc=0.3809。
- Stage 2：150 步 online RL，`group_size=4`，`entropy_coef=0.01`，KL 系数 0.1。
- 结果：最终 `test_acc=0.3887`，耗时 0.82s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 在线 RL 后准确率从 38.09% 到 38.87%，有小幅提升；reward 在 0.2578~0.3594 间波动。
- KL 在 0.1575~0.3284 间变化，说明策略在探索和保持参考模型之间来回调整。
- 这是一个极小的 toy RL 实验，不能代表真实 VLM 的推理能力；它验证的是采样、奖励、组归一化、KL 正则的完整数据流。

## 7. 与官方实现的差异

- 官方用 verifier / reward model 评价复杂多模态推理答案；
- 本课用 10 类分类正确性作为 0/1 奖励；
- 官方使用大规模模型和 verl 训练系统；
- 本课只做 online 阶段，offline MPO 见 17 课。

本地官方代码：`courses/case-library/02-vlm-families/53-internvl-3.5/code/InternVL/`；项目：<https://github.com/OpenGVLab/InternVL>。

## 8. 自测问题

1. Offline RL 和 online RL 的区别是什么？
2. 为什么需要 KL 正则？
3. 为什么同一张图要采样 G 个动作？
4. advantage 的组归一化如何降低方差？
5. 如果 reward 恒为 0 或恒为 1，梯度会怎样？
6. CascadeRL 相比单阶段 RL 有什么训练上的考虑？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\53-internvl-3.5\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 InternVL3](../../52-internvl3/README.md) · [下一课 GLM-4.1V / 4.5V](../../54-glm-4.1v-4.5v/README.md)。
