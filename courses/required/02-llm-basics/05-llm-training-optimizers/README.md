# 05 · 优化器、学习率与训练工程

> L · LLM 基础　｜　必修　｜　主论文：**Decoupled Weight Decay Regularization**

> **提示**：本课还覆盖 LoRA/QLoRA 的工程背景；重点是公式与训练稳定性，不要求重写 PyTorch。

## 先修

03 · LLM 组件：Tokenizer、归一化、激活与解码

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

训练不收敛、loss 爆炸、显存 OOM 往往不是模型结构问题，而是优化器、学习率、初始化、精度和显存管理问题。算法岗需要能解释并复现这些选择。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

训练不收敛、loss 爆炸、显存 OOM 往往不是模型结构问题，而是优化器、学习率、初始化、精度和显存管理问题。算法岗需要能解释并复现这些选择，而不是只会调用 `optimizer.step()`。本课从零实现 SGD-Momentum、Adam、AdamW 和 Adafactor 的核心更新，在小语言模型上固定初始化、数据和步数对比 loss、理论优化器状态和速度；再比较有无 warmup/cosine、梯度裁剪、权重衰减和 AMP。学完应能写出四种优化器的更新公式，解释 bias correction、L2 与 weight decay 的差异，理解混合精度、梯度累积/检查点/ZeRO 各自解决什么显存问题，并知道 LoRA 为什么能降低微调成本。

## 2. 前置知识

需要 01 课的梯度下降、链式法则和训练循环，02/03 课的 Transformer、交叉熵、归一化。数学上要熟移动平均、平方根、RMS、向量范数。工程上要知道 PyTorch 的 `param.grad`、`zero_grad()`、`no_grad()`，以及 FP32、FP16、BF16 的基本区别。若没写过手写 optimizer，可以先看 `BaseOptimizer` 的结构。

## 3. 核心概念与公式

设参数为 $\theta$，梯度 $g_t=\nabla_\theta L(\theta_{t-1})$，学习率为 $\eta$。

**SGD-Momentum** 维护动量缓冲 $v$：$v_t=\mu v_{t-1}+g_t$，$\theta_t=\theta_{t-1}-\eta v_t$；本实现采用这一形式。动量把历史梯度做指数平滑，减少震荡、加速沿一致方向的前进。

**RMSProp**：$s_t=\rho s_{t-1}+(1-\rho)g_t^2$，$\theta_t=\theta_{t-1}-\eta g_t/(\sqrt{s_t}+\varepsilon)$。它用平方梯度的移动平均给每个坐标自适应缩放，但本实验没有单独实现 RMSProp，Adam 的二阶矩部分就是它的推广。

**Adam**：$m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t$，$v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2$；因为 $m_0=v_0=0$，早期 $m$、$v$ 会偏小，所以做偏差修正 $\hat{m}_t=\frac{m_t}{1-\beta_1^t}$，$\hat{v}_t=\frac{v_t}{1-\beta_2^t}$；更新 $\theta_t=\theta_{t-1}-\eta\hat{m}_t/(\sqrt{\hat{v}_t}+\varepsilon)$。一阶矩相当于带惯性的梯度，二阶矩相当于逐坐标缩放，二者共同决定步长。

**AdamW / L2 的差别**：Adam 的 L2 正则在更新前把梯度改成 $g_t+\lambda\theta_{t-1}$，然后这个 $\lambda\theta$ 会进入 $m$、$v$ 并被自适应缩放；AdamW 则先做 $\theta\leftarrow\theta-\eta\lambda\theta$，再减去 $\eta\hat{m}/(\sqrt{\hat{v}}+\varepsilon)$。所以在 Adam 中“L2 penalty”和“weight decay”不等价，因为每个坐标受到的 $\lambda\theta$ 会被 $\sqrt{v}$ 分量除；SGD 中两者在形式上更接近，但仍要注意 weight decay 常用参数收缩实现。

**Adafactor**：对二维参数，用行、列两个向量的外积近似完整二阶矩，$v_{ij}\approx(r_i c_j)/\mathrm{mean}(r)$；一维参数保留完整 $v$。它省掉了巨大的 $v$ 矩阵，代价是近似误差。本实现在每步后还把更新向量的 RMS 裁剪到 1：若 $\mathrm{rms}(\mathrm{update})>1$，就 $\mathrm{update}\leftarrow\mathrm{update}/\mathrm{rms}$。Adafactor 的衰减采用 $\beta_{2t}=1-t^{-0.8}$，随时间缓慢增大。

**学习率调度与裁剪**：warmup 在开始若干步把学习率从很小线性升到目标值，避免随机初始化阶段的大梯度破坏参数；cosine/linear decay 再逐渐减小学习率。梯度裁剪通常按全局 L2 范数：若 $\|g\|>c$，则 $g\leftarrow g\cdot c/\|g\|$，它限制更新幅度，不是逐元素截断。

**混合精度**：FP16 动态范围窄、容易下溢/上溢，训练时常用 loss scaling；BF16 指数范围与 FP32 相近，通常不需要 loss scaling，但尾数精度较低。AMP 让矩阵乘法在低精度执行、部分累加和主权重保持 FP32，以减少显存和提速。

**显存管理**：优化器状态占用随算法变化：Adam 每个参数两份 FP32 状态（$m$、$v$），SGD-Momentum 一份，Adafactor 对矩阵只存行和列。梯度检查点用计算换显存；梯度累积用时间换 batch size；ZeRO 把优化器状态、梯度甚至参数分片到多卡。LoRA 冻结原权重，只训练低秩增量 $W+BA$（$B\in\mathbb{R}^{d\times r}$，$A\in\mathbb{R}^{r\times k}$，$r\ll\min(d,k)$），QLoRA 再叠加量化基座。

## 4. 模型结构 / 算法流程与数据流

`BaseOptimizer` 保存参数列表和学习率，`zero_grad` 把 `param.grad` 置空。`SGDMomentum` 为每个参数维护同形状的 buffer，按 `buffer.mul_(momentum).add_(grad)` 后 `param.add_(buffer, alpha=-lr)` 更新。`Adam` 为每个参数维护 $m$、$v$，按公式更新并做偏差修正；`AdamW` 继承 Adam，只把 `decoupled` 设为真，从而在相同矩估计下改为参数收缩。`Adafactor` 对二维参数维护 `v_row`、`v_col`，对一维参数维护 `v_full`，重建 $v$ 后裁剪更新 RMS。`optimizer_state_bytes` 按算法估算 FP32 状态字节数，不含参数和梯度。`CausalLM` 是字符级语言模型：词嵌入、位置嵌入、Pre-LN TransformerEncoder、最终 LayerNorm、共享 lm_head；输入 $(B,T)$，输出 $(B,T,V)$ logits。实验中 x/y 形状 $(32,32)$，logits $(32,32,65)$，参数量 73,280。

## 5. 训练目标与推理流程

训练目标是字符级 next-token 交叉熵，batch=32、steps=80、block=32；初始验证损失约 4.1905。优化器比较使用不同的合理学习率（SGD 0.05，Adam/AdamW/Adafactor 0.002），因为同一个学习率对各类优化器并非都合适；这本身说明对照实验要控制变量。理论优化器状态显示：SGD-Momentum 286.2KB，Adam/AdamW 572.5KB，Adafactor 12.9KB。实际 loss：SGD-Momentum 验证 3.0840，Adam-L2 2.9884，AdamW 2.8079，Adafactor 2.6102；在 AdamW 基线上，去掉 weight decay 为 2.8003，warmup+cosine 为 3.0699，clip=1.0 为 2.7726，AMP-BF16 为 2.8104。注意这些差异都来自 80 步 toy 训练，受初始化、步数和任务难度影响，不能外推为“某种优化器一定更好”；warmup 在很短的训练里可能只是拖慢了早期下降。推理流程是加载权重、切换到 eval、前向计算 logits，本实验没有训练后的生成阶段。

## 6. 关键设计取舍与常见误区

第一，Adam 的 bias correction 解决的是“零初始化导致早期动量和方差偏小”，不是可有可无的装饰。第二，L2 和 weight decay 在 Adam 中不等价，直接混用会导致正则强度难以复现；PyTorch 的 AdamW 是解耦实现。第三，不同优化器的学习率量纲不同，比较时必须调参或说明选择依据，否则结论不公。第四，weight decay 通常不应施加到 LayerNorm 的缩放/偏置等参数上，工程实现要区分参数组。第五，梯度裁剪是按全局范数缩放，不是把每个梯度截到 $[-c,c]$；clip 在 toy 上可能带来小幅改善，但会改变有效学习率。第六，混合精度的误差来自舍入和动态范围，FP16 需要 loss scaler，BF16 更宽容但不等于无损；评估时应看验证指标而不是只看速度。第七，梯度累积改变的是有效 batch size，不是把每一步的梯度简单变大；梯度检查点会增加重算时间；ZeRO 省显存但增加通信。第八，LoRA 只训练低秩增量，不是完整微调；rank 太小会欠拟合，实际还需注意目标层选择和合并。

## 7. 与本课机制实验的对应

本课实验直接对应 `impl/core.py` 中的优化器类：`SGDMomentum` 对应动量公式，`Adam` 的 L2 分支和 `AdamW` 的解耦分支用来对照两种权重衰减，`Adafactor` 对应分解二阶矩与更新裁剪，`optimizer_state_bytes` 对应显存估算。`run.py` 固定数据、初始化和步数，输出每种优化器的 train/val loss、耗时和理论状态内存；再在 AdamW 上做消融。结果中 AdamW 验证损失优于 Adam-L2、Adafactor 在 toy 上最低且状态只占 12.9KB、warmup+cosine 在 80 步内反而更高，这些都应作为“对现象的解释”，而不是普适结论。README 的真实任务是在 0.5B–1B 模型上做 LoRA 微调，记录 BF16、梯度累积、gradient checkpointing 下的显存峰值和吞吐，并把超参、seed、日志和 OOM 诊断写进 notes.md。

## 8. 自测与论文阅读提示

先回答 README 的七个问题，并手写一个二次函数的 SGD/Adam 更新，确认 bias correction 和 AdamW 的差别。读主论文《Decoupled Weight Decay Regularization》（arXiv:1711.05101）时重点看 L2 与 weight decay 在 Adam 中为何不相等、AdamW 的算法和实验；扩展读 Adam（arXiv:1412.6980）、Adafactor（arXiv:1804.04235）、Lion、Sophia 和 Mixed Precision（arXiv:1710.03740）。读完后回到代码，把 `Adam.decoupled` 打开/关闭观察同样配置下的差异，并思考：如果给你 80 步训练，你会如何设计一个公平的优化器对照？还要能解释梯度检查点、梯度累积和 ZeRO 分别省的是哪一块显存。

## 原始论文

- **标题**：Decoupled Weight Decay Regularization
- **作者**：Ilya Loshchilov, Frank Hutter
- **发表**：ICLR 2019（2019）
- **arXiv**：[abs/1711.05101](https://arxiv.org/abs/1711.05101)
- **PDF**：[arxiv.org/pdf/1711.05101](https://arxiv.org/pdf/1711.05101)

## 扩展论文

- [Adam: A Method for Stochastic Optimization (1412.6980)](https://arxiv.org/abs/1412.6980)
- [Adafactor: Adaptive Learning Rates with Sublinear Memory Cost (1804.04235)](https://arxiv.org/abs/1804.04235)
- [Lion: Symbolic Discovery of Optimization Algorithms (2302.06675)](https://arxiv.org/abs/2302.06675)
- [Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training (2305.14342)](https://arxiv.org/abs/2305.14342)
- [Mixed Precision Training (1710.03740)](https://arxiv.org/abs/1710.03740)
- [Training Deep Nets with Sublinear Memory Cost (1604.06174)](https://arxiv.org/abs/1604.06174)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (1910.02054)](https://arxiv.org/abs/1910.02054)
- [SGDR: Stochastic Gradient Descent with Warm Restarts (1608.03983)](https://arxiv.org/abs/1608.03983)

## 官方资源

- [PyTorch optimizer 文档](https://docs.pytorch.org/docs/stable/optim.html)
- [PyTorch AMP 文档](https://docs.pytorch.org/docs/stable/amp.html)

## 学习仓库与补充资料

- [pytorch-optimizer（多种优化器集合）](https://github.com/likyoo/pytorch_optimizer)
- [Karpathy: nanoGPT](https://github.com/karpathy/nanoGPT)
- [Hugging Face: 训练技巧和超参搜索](https://huggingface.co/docs/transformers/training)

## 读完要能回答

1. SGD+Momentum、RMSProp、Adam、AdamW 的更新公式分别是什么？
2. Adam 的 bias correction 解决什么问题？
3. L2 正则和 weight decay 在 Adam 中为什么等价/不等价？
4. Adafactor、Adam-8bit、Lion、Sophia 分别在省什么、牺牲什么？
5. 学习率 warmup + cosine/linear decay 的动机是什么？
6. 混合精度为什么会丢失精度？grad scaler 在保护什么？
7. 梯度检查点、梯度累积和 ZeRO 各解决什么显存问题？

## 机制实验（本地可跑）

从零实现 SGD-Momentum、Adam、AdamW、Adafactor 的核心更新（不调用现成 optimizer），在小 LM 上固定初始化、数据和步数对比 loss、显存和速度；再比较有无 warmup/cosine、梯度裁剪、权重衰减和 AMP。

## 真实任务（作品集）

用 0.5B-1B 小模型做一次 LoRA 微调，分别记录 BF16、梯度累积、gradient checkpointing 下的显存峰值和吞吐；把超参、seed、日志和 OOM 诊断写入 notes.md。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：04 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE](../04-llm-position-encoding/README.md) · [下一站：06 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE →](../06-llm-inference-efficiency/README.md)
