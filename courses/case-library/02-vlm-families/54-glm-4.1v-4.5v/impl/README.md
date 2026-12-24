# GLM-4.1V / GLM-4.5V 最小实现：RLCS 课程采样强化学习

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> GLM-4.1V-Thinking 的宣传点之一是 RLCS（Reinforcement Learning with Curriculum Sampling）。本课用一个 CIFAR 小策略网络实现它的教学版本：先监督预热，再按难度逐步开放类别，最后做 online policy-gradient 更新。

## 1. 一句话理解

普通 RL 对所有样本均匀采样。RLCS 把训练任务按难度排序，先用容易的任务建立策略，再逐渐加入更难的类别。这样可以减少一开始奖励太稀疏的问题。

## 2. 本课的训练流程

```text
Stage 1: supervised warmup
  小 CNN → logits → cross entropy

用监督模型计算每个类别的平均 loss：
  loss 越低 = 越容易
  order = [automobile, dog, ship, truck, ...]

Stage 2: RLCS online RL
  curriculum_stage 1: active_classes = 前 4 个容易类，50 steps
  curriculum_stage 2: active_classes = 前 6 个，50 steps
  curriculum_stage 3: active_classes = 前 8 个，50 steps
  curriculum_stage 4: 全部 10 个，50 steps

每个 RL step：
  采样 G=4 个动作 → reward=正确/错误
  advantage = (reward - group_mean) / group_std
  loss = -advantage * log_prob + 0.1 * KL(policy || reference)
```

## 3. 为什么使用课程采样

### 3.1 奖励稀疏问题

一开始就面对全部 10 类，模型采样正确的概率低，RL 梯度方差大。先从容易类别开始，模型更容易获得正奖励。

### 3.2 为什么最终要放开全部类别

只训练简单类别会导致策略忽略难类。课程采样应按阶段扩大类别范围，最后覆盖完整任务。

### 3.3 为什么保留 KL 正则

参考模型是监督 warmup 后的模型。KL 正则避免 RL 为了短期奖励而把策略带离已有知识。

## 4. 核心函数

### 4.1 `PolicyNet`

小型 CNN + 线性分类头，输出 10 类动作 logits。

### 4.2 `grpo_loss`

对同一张图采样 `group_size=4` 个类别，按组内奖励均值和标准差归一化，计算 REINFORCE 风格的策略梯度。

### 4.3 `class_mean_loss`

用监督模型的训练 loss 估计类别难度；loss 更低的类排在课程前面。

### 4.4 `sample_active`

只从当前课程活跃类别中抽样，实现“逐渐增加难度”。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`PolicyNet(d_model=64)`，57,162 参数。
- 监督 warmup：5 epochs，最终 `test_acc=0.3379`。
- 课程顺序（easy → hard）：`
automobile, dog, ship, truck, airplane, frog, bird, deer, horse, cat`。
- RLCS：4 个阶段，每个 50 steps。
- 结果：RLCS 后最终 `test_acc=0.3789`，耗时 0.97s。
- 完整输出：[results.md](results.md)。

## 6. 如何解释结果

- 监督 warmup 后准确率 33.79%，课程 RL 后提升到 37.89%。
- 阶段 1 开始只学 4 个容易类，所以整体测试准确率暂时降低到 24.61%；随着更多类别加入，准确率回升到 33.79%、35.94%、37.89%。
- 这说明公开类别增加后，模型最后确实覆盖了更宽的任务。
- 这个 toy 实验不能复现 GLM-4.1V 的真实推理能力，但验证了 curriculum sampling + policy gradient + KL 的训练路径。

## 7. 与官方实现的差异

- 官方奖励来自多任务 VLM 验证器，不只是类别正确性；
- 官方有复杂的 GUI、OCR、grounding、图表等任务及大规模模型；
- 本课使用 CIFAR 类别作为任务，用训练 loss 估计难度；
- 没有实现 VLM reward system 的完整判定逻辑；官方代码见本地 `glmv_reward/`。

本地官方代码：`courses/case-library/02-vlm-families/54-glm-4.1v-4.5v/code/GLM-V/`；项目：<https://github.com/zai-org/GLM-V>。

## 8. 自测问题

1. 为什么把任务按难度排序有助于 RL？
2. 若从 4 个类突然增加 10 个类，策略会遇到什么困难？
3. 组内归一化的作用是什么？
4. KL 正则过强会怎样？过弱会怎样？
5. 多模态任务的 reward 为什么不能只看答案字符串？
6. RLCS 与普通 supervised fine-tuning 的区别是什么？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\54-glm-4.1v-4.5v\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 InternVL 3.5](../../53-internvl-3.5/README.md) · [下一课 MiniCPM-V](../../55-minicpm-v/README.md)。
