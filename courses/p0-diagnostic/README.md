# P0.1 · 基础诊断（数学·PyTorch·评测）

> P0 · 基础诊断　｜　必修　｜　主论文：**The Matrix Calculus You Need For Deep Learning**

> **提示**：P0.1 是门禁。若诊断全过，可以只完成一道主动回忆题后跳到 L1；若不过，先补最短路径，不要开始背论文。

## 先修

无

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [基础诊断脚本（先跑）](impl/diagnostic.py)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

开始读 Transformer 之前，先确认线性代数、概率、微分、反向传播、训练循环和评测统计没有硬缺口。诊断的价值不是再上一门数学课，而是找到“哪一块不会”并补齐。

## 原始论文

- **标题**：The Matrix Calculus You Need For Deep Learning
- **作者**：Terence Parr, Jeremy Howard
- **发表**：arXiv 教学论文（2018）
- **arXiv**：[abs/1802.01528](https://arxiv.org/abs/1802.01528)
- **PDF**：[arxiv.org/pdf/1802.01528](https://arxiv.org/pdf/1802.01528)

## 官方资源

- [The Matrix Calculus You Need For Deep Learning](https://arxiv.org/abs/1802.01528)
- [Deep Learning 在线书](https://www.deeplearningbook.org/)
- [PyTorch 教程](https://docs.pytorch.org/tutorials/)

## 学习仓库与补充资料

- [Karpathy: Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
- [Karpathy: micrograd（反向传播）](https://github.com/karpathy/micrograd)
- [Karpathy: nanoGPT（训练循环）](https://github.com/karpathy/nanoGPT)
- [3Blue1Brown 线性代数](https://www.3blue1brown.com/topics/linear-algebra)
- [3Blue1Brown 微积分](https://www.3blue1brown.com/topics/calculus)

## 读完要能回答

1. softmax 加交叉熵的梯度为什么是 (p - y)/batch？
2. 交叉熵、KL 和负对数似然分别衡量什么？
3. 矩阵乘法、广播、reshape 和 transpose 在 attention 中分别出现在哪一步？
4. autograd 如何构造反向图？detach、no_grad 和 retain_graph 各自什么时候使用？
5. Adam 的一阶/二阶动量在优化什么？weight decay 和 L2 penalty 有什么区别？
6. 训练/验证/测试为什么要分开？置信区间和“随机种子波动”应如何报告？
7. 一个 7B 模型 BF16 权重需要多少显存？KV cache 随序列长度怎样增长？

## 机制实验（本地可跑）

运行 impl/diagnostic.py：先做 20 道可自动评分的选择题，再在 impl/self_check.py 手写 softmax、交叉熵、一个线性层反向传播、一个训练循环和 bootstrap 置信区间（脚本自动测试）。任一模块低于 80% 的，按 docs/foundations.md 的补课清单逐个补齐；不要凭“大概会”跳过。

## 真实任务（作品集）

用同一个训练脚本故意制造三类问题：学习率过大导致 loss 震荡、忘记 model.eval()/no_grad() 导致显存异常、训练集和验证集混用。记录日志和诊断过程，写进 notes.md。

## 完成标准

- [ ] 闭卷解释并手推 softmax + cross-entropy 的梯度
- [ ] 用 PyTorch 写出完整训练循环、验证循环和 checkpoint 保存/加载
- [ ] 能写出矩阵形状、参数量、显存估算和 KV cache 估算
- [ ] 能解释并计算 bootstrap 置信区间、数据泄漏和公平对照
- [ ] 诊断脚本正确率 ≥ 80%，错题在 notes.md 中有补课记录

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [下一站：Transformer →](../01-transformer/README.md)
