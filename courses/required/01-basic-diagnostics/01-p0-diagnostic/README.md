# 01 · 基础诊断（数学·PyTorch·评测）

> P0 · 基础诊断　｜　必修　｜　主论文：**The Matrix Calculus You Need For Deep Learning**

> **提示**：第 01 课是门禁。若诊断全过，可以只完成一道主动回忆题后直接进入第 03 课（LLM 组件）；若不过，先补最短路径，不要开始背论文。

## 先修

无

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [基础诊断脚本（先跑）](impl/diagnostic.py)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

开始读 Transformer 之前，先确认线性代数、概率、微分、反向传播、训练循环和评测统计没有硬缺口。诊断的价值不是再上一门数学课，而是找到“哪一块不会”并补齐。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

这门课是读 Transformer 之前的“体检”，不是把数学课再上一遍。它用 20 道可自动评分的选择题，加上手写的 softmax、交叉熵、线性层反向传播、训练循环和 bootstrap 置信区间，帮你定位线性代数、概率、微分、反向传播、训练工程和评测统计里的硬缺口。每个模块低于 80% 就按补课清单去补，不要凭“大概会”跳过。学完应能闭卷回答七个问题：softmax 加交叉熵的梯度、交叉熵/KL/负对数似然的关系、attention 中的矩阵形状、autograd 的机制、Adam 与 weight decay、数据划分与置信区间、参数量和 KV cache 的显存估算。

## 2. 前置知识

只需要会 Python 基本语法，能读写 PyTorch 张量，理解循环和函数即可。线性代数、概率、微积分可以从零补：矩阵乘法、广播、链式法则、条件概率、期望与方差、梯度下降。建议先装好 CPU 或 CUDA 版 PyTorch 并能跑通一个最小训练脚本。不要先背论文，先把“形状、梯度、数值稳定”三件事弄清楚。

## 3. 核心概念与公式

记一个样本的 logits 为 $z\in\mathbb{R}^C$，类别数为 $C$。softmax 定义为

$$
p_i=\frac{\exp(z_i)}{\sum_j\exp(z_j)}
$$

交叉熵对单个样本为 $L=-\log p_y$（$y$ 是真实类别），对一个 batch 取平均：$L=-\frac{1}{N}\sum_n\log p_{n,y_n}$。它与负对数似然等价；KL 散度 $\mathrm{KL}(p\|q)=\sum_i p_i\log(p_i/q_i)$ 衡量两个分布的距离，交叉熵 $H(p,q)=H(p)+\mathrm{KL}(p\|q)$，所以最小化交叉熵等价于在真实分布固定时最小化 KL。对 softmax 输出，交叉熵对 logits 的梯度有非常干净的闭式：

$$
\frac{\partial L}{\partial z}=\frac{p-y}{N}
$$

其中 $y$ 是 one-hot 标签。这个式子会在后面 attention、语言模型里反复用到。

线性层把 $x\in\mathbb{R}^{N\times D}$ 映射为 $z=xW^\top+b$，$W\in\mathbb{R}^{C\times D}$、$b\in\mathbb{R}^C$、$z\in\mathbb{R}^{N\times C}$。于是 $\frac{\partial L}{\partial W}=\left(\frac{p-y}{N}\right)^\top x$，形状 $(C,D)$；$\frac{\partial L}{\partial b}=\sum_n\frac{p-y}{N}$，形状 $(C,)$。

Adam 维护一阶矩 $m$ 和二阶矩 $v$：$m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t$，$v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$；为了修正零初始化带来的早期偏差，使用 $\hat{m}_t=\frac{m_t}{1-\beta_1^t}$、$\hat{v}_t=\frac{v_t}{1-\beta_2^t}$，更新 $\theta_t=\theta_{t-1}-\frac{\eta\hat{m}_t}{\sqrt{\hat{v}_t}+\varepsilon}$。AdamW 的解耦权重衰减是 $\theta\leftarrow\theta-\eta\lambda\theta$，再减去自适应梯度；而 Adam 中的 L2 是把 $\lambda\theta$ 加进梯度 $g$ 后再做自适应缩放，两者并不等价。

评测方面：把样本均值作为点估计，bootstrap 是有放回重采样 $B$ 次，每次算一个均值，再取 $\alpha/2$ 和 $1-\alpha/2$ 分位数得到置信区间。覆盖率是重复实验中真实参数落入区间的比例。显存方面，BF16 权重占用 $2\times\text{参数量}$ 字节；KV cache 是两个部分组成（$K$ 和 $V$），字节数为 $2\times\text{层数}\times\text{KV 头数}\times\text{每头维度}\times\text{batch}\times\text{序列长度}\times\text{每元素字节数}$。

## 4. 模型结构 / 算法流程与数据流

`impl/core.py` 把最基础的算子拆开写。`get_device` 选择设备，`set_seed` 同时固定 NumPy 和 PyTorch；`softmax` 先减去最大值再指数归一化，避免 exp 溢出；`cross_entropy` 用 log_softmax 加 `nll_loss`；`softmax_ce_grad` 直接实现上面的 $(p-y)/N$。`linear_forward_backward` 的前向是 $\text{logits}=xW^\top+b$，得到 $(N,C)$，反向用 `grad_logits.T @ x` 得到 $dW$，用 `grad_logits.sum(dim=0)` 得到 $db$。`make_toy_data` 生成二维高斯特征的二分类数据，标签由线性边界加噪声决定。`fit_logistic` 用全批量梯度下降：$\text{score}=xw+b$ 形状 $(N,1)$，把它和全零列拼接成 $(N,2)$ 的 logits，算交叉熵，反向传播，用 `no_grad` 手动更新 $w$、$b$ 并清零梯度；如果损失非有限或大于 $10^6$，就记录发散步并停止。`evaluate_logistic` 在 `no_grad` 下只求损失。bootstrap 的 `bootstrap_ci` 返回置信区间和样本均值；`bootstrap_coverage` 反复生成均值为 1.0 的样本检验覆盖率。最后两个函数分别估算 BF16 权重和 KV cache。

## 5. 训练目标与推理流程

训练目标是让模型对训练数据的交叉熵最小。线性二分类器以 0.0 和 $\text{score}$ 拼成两个 logits，等价于用 sigmoid 建模正类概率。因为是全批量、没有动量，学习率决定更新步长：太大会在谷底来回震荡甚至发散，太小则在给定步数内几乎不下降；代码里的发散检测就是为此服务。推理/评估阶段只需要前向，关闭梯度，记录损失而不是更新参数。bootstrap 实验则模拟“同一个统计量换一批样本会怎样波动”，用来区分真实差异和随机种子波动。

## 6. 关键设计取舍与常见误区

第一，数值稳定不是可选项。softmax 不减去最大值会溢出，交叉熵应直接使用 log_softmax 而不是先 softmax 再取 log。第二，autograd 的反向图记录所有需要梯度的前向运算，`detach` 把张量从梯度图中摘出，`no_grad` 关闭整段记录，`retain_graph` 只在需要多次反向时使用；写训练循环时忘记清零梯度是常见错误。第三，weight decay 和 L2 penalty 在 Adam 中不同，不能把它们当成同一个超参数。第四，训练集、验证集、测试集必须分开，预处理、特征选择、超参搜索发生在验证集上；测试集只能最后用一次，避免数据泄漏。第五，报告结果时应同时给出多种子和置信区间，而不是只报一次最好结果。第六，显存估算要区分“权重”和“激活/KV cache”；7B 模型 BF16 权重约为 14 GB，但实际训练和推理还要加上优化器状态、梯度和激活，不能只按权重下结论。

## 7. 与本课机制实验的对应

`impl/diagnostic.py` 负责 20 道选择题和模块晋级；`impl/run.py` 调用 `core.py` 做梯度检查、学习率对照、数据泄漏对照、bootstrap 和显存估算。实际结果中，softmax、交叉熵和线性层梯度检查的最大误差在 $10^{-16}$ 量级，说明手写公式与 autograd 一致。学习率 0.1 时训练/验证损失约为 0.1852/0.1919；0.0001 时几乎不下降（约 0.6839）；极大学习率出现明显不稳定。数据泄漏实验把验证集信息带入训练后，干净验证损失 0.1919 变为 0.2053，说明指标被污染。bootstrap 均值为 1.0249、95% 区间为 $[0.7288, 1.3319]$，$n=20$ 的区间宽度 0.9497，$n=200$ 时缩到 0.2878，覆盖率 0.9050，符合“样本越多区间越窄、置信区间不是万能”的直觉。7B BF16 权重估为 14.00 GB，Llama-7B 在 4k/8k 序列下的 KV cache 估为 2.000/4.000 GiB，正好体现随序列线性增长。

## 8. 自测与论文阅读提示

先合上讲义回答本课 README 的七个问题，尤其要能手推 $(p-y)/N$，并写出线性层 $dW$、$db$ 的形状。然后读主论文《The Matrix Calculus You Need For Deep Learning》（arXiv:1802.01528），重点看 Jacobian、链式法则、向量对向量求导和 element-wise 运算的写法；读完回看 `core.py`，确认每个公式都能对应到一行代码。可配合 Karpathy 的 micrograd/nanoGPT 理解反向传播和训练循环。读完检查：你会不会把 batch 维度、类别维度和特征维度搞混？会不会在报告里只给一个随机种子？如果答案是否定的，说明这课达标了。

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

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [下一站：02 · Transformer →](../../02-llm-basics/02-transformer/README.md)
