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
- [原始论文详解](paper/README.md)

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

本课实验直接对应 `impl/core.py` 中的优化器类：`SGDMomentum` 对应动量公式，`Adam` 的 L2 分支和 `AdamW` 的解耦分支用来对照两种权重衰减，`Adafactor` 对应分解二阶矩与更新裁剪，`optimizer_state_bytes` 对应显存估算。`run.py` 固定数据、初始化和步数，输出每种优化器的 train/val loss、耗时和理论状态内存；再在 AdamW 上做消融。结果中 AdamW 验证损失优于 Adam-L2、Adafactor 在 toy 上最低且状态只占 12.9KB、warmup+cosine 在 80 步内反而更高，这些都应作为“对现象的解释”，而不是普适结论。README 的真实任务是在 0.5B–1B 模型上做 LoRA 微调，记录 BF16、梯度累积、gradient checkpointing 下的显存峰值和吞吐，并把超参、seed、日志和 OOM 诊断记录清楚。

## 8. 自测与论文阅读提示

先回答 README 的七个问题，并手写一个二次函数的 SGD/Adam 更新，确认 bias correction 和 AdamW 的差别。读主论文《Decoupled Weight Decay Regularization》（arXiv:1711.05101）时重点看 L2 与 weight decay 在 Adam 中为何不相等、AdamW 的算法和实验；扩展读 Adam（arXiv:1412.6980）、Adafactor（arXiv:1804.04235）、Lion、Sophia 和 Mixed Precision（arXiv:1710.03740）。读完后回到代码，把 `Adam.decoupled` 打开/关闭观察同样配置下的差异，并思考：如果给你 80 步训练，你会如何设计一个公平的优化器对照？还要能解释梯度检查点、梯度累积和 ZeRO 分别省的是哪一块显存。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Decoupled Weight Decay Regularization
- 作者：Ilya Loshchilov, Frank Hutter
- 发表：ICLR 2019（2019）
- arXiv：<https://arxiv.org/abs/1711.05101>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only llm-training-optimizers --papers`）

### 1. 研究背景与问题

权重衰减（weight decay）与 L2 正则化在深度学习的日常语言里常被混用。许多框架把优化器中的正则项直接称为 `weight_decay`，用户设置一个系数，却未必知道它到底是在每一步单独把权重乘上一个收缩因子，还是把“权重平方范数的梯度”加进损失梯度再做自适应更新。随机梯度下降（SGD）的情形下，二者可以得到等价关系，只要把 L2 系数按学习率重新缩放；但 Adam 等自适应梯度方法会按历史梯度逐坐标缩放梯度，这会破坏上述等价性。于是，同一个“weight decay”数值在 SGD 和 Adam 中可能代表完全不同的正则化机制，在 Adam 中甚至可能导致某些权重长期得不到足够的衰减。

这一区分有直接的实践背景。2017 年前后，图像分类等任务上最好的结果仍主要由 SGD with momentum 取得，而 Adam 虽然收敛快、对超参数相对宽容，却常在泛化上落后于精心调参的 SGD。已有解释包括尖锐极小值、自适应梯度方法的固有偏差等，但论文从正则化形式入手：是不是因为主流库给 Adam 实现的其实是 L2 正则，而 L2 在自适应梯度下并不等价于真正的 weight decay，才导致 Adam 的泛化表现被低估？

论文要回答三个层次的问题。第一，能否证明 L2 正则与权重衰减在什么条件下等价、在什么情况下不等价？第二，如果不等价，如何在 Adam 中恢复真正的权重衰减，而又不改变自适应梯度更新的主体？第三，这种“解耦”的权重衰减是否能改善泛化，是否能让 Adam 在图像分类上接近甚至竞争 SGD with momentum，并使学习率与权重衰减两个超参数更容易分别调节？作者要提出的不是新的网络结构，而是优化器更新规则层面的修正。

### 2. 核心贡献

第一，论文指出 L2 正则化和权重衰减在自适应梯度算法中一般不等价。对普通 SGD，二者可以通过把 L2 系数设为权重衰减系数除以学习率而等价；但对 Adam 这类带坐标自适应缩放的方法，正则项会进入梯度并被二阶矩一起归一化，导致“历史上梯度较大的坐标被正则得更少”，无法还原为统一的权重衰减。

第二，论文提出 AdamW。它把权重衰减从基于损失的梯度更新中拆出，先按学习率对当前权重做独立的收缩，再执行 Adam 的自适应梯度步。论文还给出 SGDW 版本，把同样的解耦思想用于 SGD with momentum。这个改动形式简单，却改变了正则化与自适应预条件器的相互作用。

第三，论文从理论上分析了几个关键情形。对 SGD，标准 weight decay 等价于在损失上加入按学习率缩放的 L2 项；对自适应梯度方法，论文证明不存在一个统一的 L2 系数能复制权重衰减轨迹；在固定预条件器的简化情形下，weight decay 等价于对参数坐标做尺度修正后的 L2 正则。论文还借助贝叶斯滤波视角，把自适应优化器看作状态估计，并说明解耦权重衰减对应状态转移先验中的收缩，因而与后验不确定性解耦。

第四，论文通过系统的图像分类实验验证做法。它比较 Adam 加 L2 正则与 AdamW，在固定学习率、阶梯衰减和余弦退火三种学习率调度下扫描学习率和权重衰减，观察测试错误率；并在 CIFAR-10、ImageNet32x32 等设定和不同训练预算下重复实验。结果显示 AdamW 的泛化明显更好，学习率和权重衰减的较优区域更可分离。

第五，论文开放实验代码，并指出该修改已被社区采用并进入 TensorFlow、PyTorch 等实现。此后 AdamW 成为训练 Transformer、卷积网络和扩散模型的常见默认优化器，影响远超论文当时的图像分类实验。

### 3. 方法与结构

设第 $t$ 步的批次梯度为 $g_t=\nabla f_t(\theta_{t-1})$，学习率为 $\eta$，权重衰减系数为 $\lambda$。标准的权重衰减（Hanson 与 Pratt 的形式）是

$$
\theta_t=(1-\lambda)\theta_{t-1}-\eta g_t.
$$

在普通 SGD 中，若把 L2 正则项 $\frac{\lambda'}{2}\|\theta\|_2^2$ 的梯度加进总梯度，则更新为

$$
\theta_t=\theta_{t-1}-\eta\left(g_t+\lambda'\theta_{t-1}\right)
=(1-\eta\lambda')\theta_{t-1}-\eta g_t.
$$

令 $\lambda'=\lambda/\eta$，两者完全一致。这个等价关系看似说明 weight decay 就是 L2，但它要求对 L2 系数做与学习率有关的重参数化；当学习率随调度变化或在不同优化器中使用时，二者的区别就被掩盖了。SGD 的每一步缩放都是统一的，学习率和权重衰减可以在这个意义下互换；Adam 则不同。

Adam 维护一阶和二阶矩估计：

$$
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2,
$$

并做偏差修正

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}.
$$

常见的“Adam + L2”写法把正则梯度并入总梯度，即先令 $g_t^{\mathrm{L2}}=g_t+\lambda\theta_{t-1}$，再用这个总梯度更新 $m_t$、$v_t$ 和参数。这样，正则项 $\lambda\theta_{t-1}$ 会同时进入一阶矩和二阶矩，随后又被 $\sqrt{\hat v_t}+\epsilon$ 逐坐标缩放。结果不再是“所有参数每步按同一比例收缩”：某个坐标的历史梯度较大时，它的二阶矩较大，其正则项在分母中被压得更小；历史梯度较小的坐标反而可能被相对更强地正则。这与“无论梯度大小，权重都按固定衰减率收缩”的原始定义不相同。

论文的 Proposition 2 用一般自适应优化器 $\theta_{t+1}\leftarrow\theta_t-\alpha M_t\nabla f_t(\theta_t)$ 说明：只要 $M_t$ 不是标量乘单位矩阵，就不存在一个 L2 系数 $\lambda'$，使“不加 weight decay、只加 L2”与“加 weight decay、不加 L2”产生完全相同的迭代轨迹。直观上，$M_t$ 预先改变了各坐标的有效学习率，而 L2 梯度也被 $M_t$ 缩放；要让每步收缩量对所有坐标都一致，就必须把 $\lambda'$ 设成与 $M_t$ 有关的矩阵，而不是一个标量。论文进一步在固定预条件器 $M_t=\operatorname{diag}(s)^{-1}$ 的简化情形下证明：自适应优化器加 weight decay 等价于对损失加入坐标尺度修正后的 L2 项，惩罚的是 $\theta\odot\sqrt{s}$，因此不能把它写成对所有坐标一视同仁的 L2。

AdamW 的修正是直接解耦。它仍然用总损失梯度计算 $m_t$、$v_t$ 和偏差修正，但在参数更新时单独做权重收缩：

$$
\theta_t=(1-\eta\lambda)\theta_{t-1}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

论文原始算法还用一个调度乘子 $\eta_t$ 与基础学习率 $\alpha$ 区分学习率调度；把二者合成有效学习率 $\eta$，上式就是其核心。与 Adam + L2 相比，权重衰减不再经过一阶矩、二阶矩和分母，而是独立作用于 $\theta_{t-1}$。因此，不论某个坐标的历史梯度大还是小，它都被同一个比例 $\eta\lambda$ 收缩；Adam 的自适应项只负责基于损失的更新。这个改动不需要额外参数张量，也不改变前向计算和梯度计算的数据流，只是把优化器的更新步骤拆成“自适应梯度更新”和“权重衰减”两部分。

论文从贝叶斯滤波角度给出一个统一解释：把每个时间步的参数 $t$ 看作状态，把批次损失看作观测似然，自适应梯度更新对应根据新观测更新后验均值；权重衰减则对应状态转移先验中的平均收缩。Aitchison 的高斯滤波框架下，先验均值按 $(I-A)\theta_t$ 变化，取 $A=\lambda I$ 时，正是每步把当前参数按 $1-\lambda$ 收缩，而且这个先验收缩不需要依赖每个参数的后验不确定性。L2 正则化则要求正则化强度与参数的不确定性或尺度发生耦合。这个解释不是证明 AdamW 在所有条件下都最优，但说明了为什么在自适应优化器里，解耦的收缩更接近“weight decay”的原意。

从训练流程看，一个优化器步骤依次是：前向计算损失、反向计算梯度 $g_t$、更新 Adam 的一阶和二阶矩、做偏差修正、计算自适应梯度步、对当前参数施加独立权重衰减，最后得到新参数。矩阵、偏置以及归一化层参数是否也参与权重衰减，通常需要按参数组配置；论文讨论的是优化器形式本身，实际应用不应把“解耦”误解为“所有参数都必须同样衰减”。特别是偏置和归一化缩放参数常被排除在 weight decay 之外，这属于工程上的参数分组选择，应与 AdamW 的核心公式分开理解。

### 4. 数据、训练与实验设置

论文的实验主要是图像分类，而非机器翻译或语言模型预训练。作者沿用 Shake-Shake 正则化工作的模型和代码，在 CIFAR-10 上训练 26 层、两支残差分支、首层宽度 64 的 ResNet，约 11.6M 参数，以及首层宽度 96、约 25.6M 参数的更大版本。训练使用标准的 CIFAR 数据增强，batch 大小为 128，基础训练预算为 100 个 epoch。实验还覆盖了更长训练预算，论文摘要式的回顾提到从 100 到 1800 个 epoch 的不同预算，用来说明结论不只是在短训练中成立。除 CIFAR-10 外，论文还在 ImageNet32x32 上做实验，后者是约 120 万张 32 乘 32 像素图像的降采样 ImageNet，用来检验在更大类别数、更多图像下是否仍然成立。

实验的第一个维度是权重衰减的形式。作者在相同网络、数据和训练轮数下比较 Adam 加 L2 正则与 AdamW，并扫描初始学习率与权重衰减系数。这个比较的关键不是让两个优化器在各自“最好的结果”上比较，而是画出学习率和正则强度构成的二维测试错误率网格，观察解耦是否使较优区域更平坦、更不容易因学习率变化而失效。作者还在 SGD 上比较 L2 与解耦的 SGDW，用来说明等价性成立的条件以及解耦在 SGD 中同样合理。

第二个维度是学习率调度。实验分别使用固定学习率、在固定 epoch 处下降的阶梯调度，以及余弦退火。对每个调度和权重衰减形式，作者训练相同模型，比较最优测试错误率及超参数耦合程度。论文强调，Adam 虽然自适应地缩放每个坐标，但仍能从全局学习率乘子调度中获益；这部分是为了判断权重衰减和调度的交互是否会使 AdamW 的优势只在某种调度下出现，而不是只报告一个配置。

第三个维度是训练预算和数据集。CIFAR-10 上考察 100 到 1800 个 epoch 的不同训练长度，比较解耦权重衰减在短训练和长训练下的表现；ImageNet32x32 则把实验扩展到约 120 万张图像和 100 个类别之外更大规模的分类任务。论文还比较 AdamW 与 SGD with momentum，目标是检验解耦权重衰减能否让 Adam 在该任务上与 SGD 竞争。这里的评估指标是测试错误率，实验报告多个设置、多个学习率和多个权重衰减系数下的网格结果，而不是单一随机种子的一个点估计；阅读时仍要注意，不同模型宽度、训练轮数和调度之间的绝对错误率不能直接混用。

在实现细节上，论文的 AdamW 默认使用 $\beta_1=0.9$、$\beta_2=0.999$、$\epsilon=10^{-8}$ 一类常见设置，学习率和权重衰减在每次实验中扫描；动量、批大小、数据增强和网络结构不是论文的主要变量。论文实验使用的是当时的 PyTorch 代码和 Shake-Shake 代码库，模型是卷积网络而非 Transformer。这里没有语言建模数据、没有指令微调、没有大语言模型；因此论文的结论应当概括为“解耦权重衰减改善了当时图像分类中 Adam 的泛化”，而不是“AdamW 在所有任务上无条件优于所有优化器”。

### 5. 主要结果与证据

最核心的结果是：在论文的系统比较中，AdamW 的测试错误率明显优于 Adam 加 L2 正则。论文在引言中报告，在多种权重衰减形式、训练预算和学习率调度下，解耦权重衰减相对 L2 形式取得约 15% 的相对测试错误率改善。这个数字应理解为在其图像分类实验和所选模型/数据下，不同正则化形式之间的相对差异，而不是对所有模型、数据集和训练预算都成立的固定增益；它也不是“AdamW 让准确率提高 15 个百分点”。其证据来自学习率与权重衰减的网格：在固定学习率、阶梯衰减和余弦退火下，AdamW 的较低错误率区域都更广，且与 L2 的差异随调度不同而变化。

第二个结果是学习率和权重衰减的交互方式发生改变。在 Adam 加 L2 中，学习率同时影响自适应梯度步和 L2 项被缩放的方式，因而学习率改变会同时改变正则化的有效强度；在 AdamW 中，权重衰减项直接以 $\eta\lambda$ 的形式出现，因此其与基础学习率的耦合仍然存在，但不再通过二阶矩和分母产生额外的坐标依赖。论文观察到 AdamW 的权重衰减系数有更宽的可用范围，较优学习率的区域也更容易分离，这意味着实践者可以更独立地搜索两个超参数。这个结论支持“解耦使超参数更可解释、更易调”的主张，但并不意味着两个超参数完全独立，也不意味着可以忽略学习率调度。

第三，AdamW 使 Adam 在图像分类上重新具有竞争力。此前 Adam 在该类任务上常被 SGD with momentum 超过，论文认为一个重要原因是当时的 Adam 实现把 L2 正则误当作 weight decay。换成 AdamW 后，Adam 在 CIFAR-10 等任务上的表现足以与调好的 SGD with momentum 竞争，在若干设置下达到有竞争力的结果。论文并不是说 AdamW 在所有数据集上都击败 SGD，而是说采用正确的权重衰减后，先前“Adam 泛化差”的印象至少有一部分可归因于正则化实现错误，而非 Adam 本身的全部问题。

第四，论文在 ImageNet32x32 和更长训练预算下重复验证，说明结论不是只对 100 个 epoch 的 CIFAR-10 训练成立。随着训练轮数增加，最优权重衰减会变化，呈现在给定训练预算下需要相应调节正则强度的现象；固定 $\lambda$ 可能在短训练中过弱、在长训练中过强。这一点与论文的观察“训练预算越长，最优权重衰减通常越小”有关。论文还指出，AdamW 与余弦退火等调度结合时效果更好，这说明解耦权重衰减不排斥学习率调度，而是与调度共同决定最终泛化。

第五，理论分析给出了可检验的机制解释，而不是把结果归因于随机性。Proposition 1 的 SGD 等价关系说明为什么过去容易把两者混同；Proposition 2 说明自适应预条件器打破等价；Proposition 3 说明固定预条件器下的权重衰减等价于对参数坐标做尺度调整的 L2 惩罚。实验上，AdamW 与 Adam-L2 的差异方向与理论解释一致：当各坐标历史梯度差异越大、二阶矩越不均匀时，L2 正则的坐标间差异越明显，而解耦权重衰减保持统一收缩。论文并没有给出“AdamW 一定收敛到更好极小值”的严格定理，而是把数学澄清与经验验证结合起来。

### 6. 局限与影响

论文的实证范围相对集中。它主要研究卷积网络在 CIFAR-10、ImageNet32x32 等图像分类任务上的表现，并未覆盖 Transformer、语言建模、目标检测、强化学习或大规模预训练。因此，论文能强力支持“在图像分类中 AdamW 优于 Adam 加 L2”的结论，却不能单独证明在亿级参数语言模型上 AdamW 在所有方面都优于其他优化器。后续大模型实践选择 AdamW，是结合了稳定性、显存、分布式实现、学习率调度和大量任务经验的结果，不能全部回溯为这篇论文的实验结论。

第二，论文没有解决权重衰减的最优设置问题。即使解耦之后，最优权重衰减仍取决于数据集、模型规模、训练时长、batch 大小和学习率调度；论文自己的结果也显示，训练预算变长时最优权重衰减会变化。论文使权重衰减与学习率在更新规则层面解耦，但不意味着可以直接固定一个 $\lambda$ 或完全免除超参数搜索。良好的实践仍需在验证集上选择学习率、权重衰减和调度，并对偏置、归一化参数做合理分组。

第三，理论分析使用的固定预条件器等简化，和实际 Adam 的时变二阶矩仍有距离。Proposition 2 说明了不存在精确的 L2 等价，固定预条件器的 Proposition 3 则给出了尺度修正 L2 的直觉，而实际 Adam 的 $v_t$ 每步变化，无法用一个固定对角矩阵完全概括。论文也没有给出 AdamW 的收敛率、非凸优化全局最优性或泛化界；它的贡献是更准确地建模正则化机制，而不是提供完整的优化理论。

第四，实验大多报告测试错误率和超参数网格，虽然覆盖多个学习率和训练轮数，但这种“在大量设置中比较最优区域”的做法也要求读者区分每个配置下的绝对差异与整体趋势。数据增强、Shake-Shake 正则、模型宽度和 batch size 都固定为特定值，其他规模或任务可能改变差异大小。论文没有系统给出置信区间或随机种子波动，因此在很小的错误率差上不宜过度解读。

尽管如此，AdamW 的影响极为广泛。它很快被 PyTorch、TensorFlow 等框架作为独立优化器实现，`AdamW` 与 `weight_decay` 成为训练 Transformer、视觉模型、扩散模型和多模态模型时的常见组合。后续工作进一步强调：权重衰减应与学习率、batch size、训练 token 数一起调节；偏置和归一化参数通常不施加或分别设置权重衰减；在分布式训练中，权重衰减应按全局 batch 或更新次数做相应缩放。这些工程细节并不推翻论文的核心结论，而是把它推广到 Transformer 和大规模训练。论文也提醒实践者，看到库中的 `weight_decay` 时，应确认它是解耦权重衰减还是加入梯度的 L2，并确认实现是否在低精度、梯度累积和参数分组下正确处理了更新顺序。

### 7. 阅读路线与思考题

阅读时先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`，扩展论文与官方资源见课程 README。建议先读摘要和引言，抓住“L2 与 weight decay 在 SGD 中等价、在 Adam 中不等价”这一主线；再读第 2 节的权重衰减、SGD 等价关系和 AdamW 算法；接着读第 3 节的贝叶斯滤波解释和第 4 节的实验；最后回到课程实现，检查 `Adam` 与 `AdamW` 的区别是在梯度上做正则，还是在参数更新时单独做收缩。阅读第 3 节时可以把它当作一种解释性视角，重点仍是第 2 节中可以直接核对的公式与 Proposition。

可以带着以下问题读。第一，为什么 SGD 中 weight decay 与 L2 正则等价，但等价关系需要 $\lambda'=\lambda/\eta$，这为什么意味着 L2 系数与学习率耦合？第二，Adam 中加入 L2 后，正则项为什么会进入二阶矩，为什么历史梯度大的坐标反而被相对更少地正则？第三，AdamW 的更新顺序是怎样的，权重衰减为什么不应进入一阶矩、二阶矩和偏差修正？第四，论文的 Proposition 2 证明了什么、没有证明什么，为什么固定预条件器下的 Proposition 3 只能作为直觉？第五，论文在 CIFAR-10 和 ImageNet32x32 上分别比较了哪些学习率调度、哪些权重衰减形式，为什么需要看学习率与 $\lambda$ 的二维网格，而不是只比较两个最优点？第六，为什么更长的训练预算通常需要重新选择权重衰减，这和大 batch、学习率调度有什么关系？第七，课程实现中把 `decoupled` 打开和关闭分别对应哪段代码，如何固定数据、初始化和步数做公平比较？第八，AdamW 进入大模型训练后还有哪些新工程问题，例如参数分组、低精度状态、梯度累积和分布式分片？第九，看到某一实验里 AdamW 的验证损失更低时，应当追问哪些变量是否被控制？如果能手写出 AdamW 的完整更新式，并解释它为什么是“解耦”的，就理解这篇论文的主干。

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

用 0.5B-1B 小模型做一次 LoRA 微调，分别记录 BF16、梯度累积、gradient checkpointing 下的显存峰值和吞吐；记录超参、seed、日志和 OOM 诊断。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：04 · 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE](../04-llm-position-encoding/README.md) · [下一站：06 · LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE →](../06-llm-inference-efficiency/README.md)
