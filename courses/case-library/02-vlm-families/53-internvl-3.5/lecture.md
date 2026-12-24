# 53 · InternVL 3.5 知识点与原理讲解

## 1. 这课解决什么问题

InternVL 3.5 面向“通用性、推理、效率”继续推进开源 VLM。README 关注其推理训练/测试改进、级联式强化学习（cascaded RL）、效率优化、多图/视频/grounding 支持和部署成本。机制实验聚焦 CascadeRL 的 online RL 阶段：模型先监督 warmup，再自己采样答案，用奖励优化策略，并用 KL 让策略不要远离参考模型。

这课要回答：offline RL（如 MPO 偏好优化）和 online RL 有什么区别；为什么要组采样、组内归一化 advantage；KL 正则做什么；reward 恒定时为什么没有梯度；级联式训练相比单阶段有哪些考虑。CIFAR 分类只是 toy 环境：动作是 10 个类别，reward 是“是否答对”。

## 2. 前置知识

策略 $\pi_\theta(a\mid x)$、类别分布与 softmax；采样、log 概率；REINFORCE 与 baseline；优势函数、方差；熵与探索；KL 散度；参考模型（冻结）；监督 warmup；交叉熵；组采样（GRPO 思想）。关键区分：监督学习用标签最大化 $\log\pi(\text{标签})$，RL 用自己的采样动作和 reward 更新；REINFORCE 的梯度是 $\mathbb{E}[\nabla\log\pi(A\mid X)\cdot R]$，减去 baseline 可降方差。

## 3. 核心概念与公式

本课策略把图像 $x$ 映射成 $\text{logits}\in\mathbb{R}^{10}$，采样动作 $a\sim\text{Categorical}(\mathrm{softmax}(\text{logits}))$。对每张图采 $G=4$ 个动作，奖励 $r_g=\mathbf{1}[a_g=y]$（答对 1，否则 0）。组内归一化：$\mu=(1/G)\sum_g r_g$，$\sigma=\sqrt{(1/G)\sum_g(r_g-\mu)^2+\varepsilon}$，advantage $A_g=(r_g-\mu)/\sigma$。策略梯度损失 $L_{\text{pg}}=-(1/(BG))\sum_{g,b} A_g\cdot\log\pi(a_g\mid x_b)$（实现中在 $(G,B)$ 上取 mean）。另外用熵鼓励探索：$H=-\sum \pi\log\pi$，总 RL 损失为 $L_{\text{pg}}-c_{\text{ent}}\cdot H$，$c_{\text{ent}}=0.01$。

KL 正则把策略拉向参考模型：$\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})=\sum_a\pi_\theta(a\mid x)\cdot\log\frac{\pi_\theta(a\mid x)}{\pi_{\text{ref}}(a\mid x)}$。`run.py` 用 F.kl_div(F.log_softmax(logits), F.softmax(ref_logits), reduction="batchmean") 逐样本算 KL，再取 batch 平均；总损失 $=\text{rl\_loss}+0.1\cdot\mathrm{KL}$。参考模型是 warmup 后的副本，参数冻结。

为什么需要组归一化？如果直接用 reward，答对样本的梯度方向好、答错样本的梯度方向坏，但不同图片难度不同，reward 尺度也不一。用组内均值作 baseline、再除以标准差，就得到“相对本组平均水平”的优势：比组内平均好就正、差就负，尺度也被一致化。极端情况若组内 reward 全相等（全 0 或全 1），$A=0$，策略梯度项为 0，只有 entropy/KL 可能提供信号；这就是“奖励恒定时梯度消失”的根源。

## 4. 模型结构 / 算法流程与数据流

PolicyNet：三层卷积 $(3\to32,\ s=2;\ 32\to64,\ s=2;\ 64\to D,\ s=1)$ + BN/ReLU + 全局平均池化 $\to$ Linear$(D,10)$。`run.py` 的数据流：图像 $(B,3,32,32)$ $\to$ logits $(B,10)$；$\text{Categorical}(\text{logits})$ 采样 actions $(G,B)$；log_probs $(G,B)$；rewards $(G,B)$；advantages $(G,B)$；loss 标量。run.py 先 6 个 epoch 监督训练（batch 64，AdamW lr=2e-3），记录 before_rl 的 test_acc；再 deepcopy 出 reference 并冻结；最后做 150 步 online RL（batch 32，AdamW lr=3e-4，weight_decay=0），每 25 步评估 test_acc、reward、KL。

真实 VLM 中，动作是生成 token 或答案，reward 可能来自规则验证、奖励模型或 verifier；CascadeRL 把 offline RL（MPO）与 online RL 串成阶段，先利用已有偏好数据，再让策略在采样中探索。本课只实现 online 阶段，不实现 MPO 与大规模训练系统。

## 5. 训练目标与推理流程

本课先做交叉熵 warmup，再做在线策略优化，评估始终用测试集 argmax 准确率。结果（本地 results.md）：模型 57,162 参数；warmup 6 epochs 后 before_rl test_acc=0.3809；online RL 150 步、group_size=4、entropy_coef=0.01、KL 系数 0.1，最终 after_rl test_acc=0.3887；期间 reward 在 0.2578–0.3594 间波动，KL 在 0.1575–0.3284 间变化。

可以看到提升很小，原因包括：任务太简单、warmup 后的策略已较稳定、150 步很短、组采样 4 个动作的方差仍大、KL 系数把模型拉回参考模型。另一个观察是：在线阶段每步只处理随机抽样的图像，评测却覆盖整个测试集，因此策略在难类上的波动不会立刻反映在单批 reward 里；判断 RL 是否有效应看多次评测与多种子，而不是单个 25 步记录。这个实验的价值是验证数据流：采样 $\to$ 奖励 $\to$ 组归一化 advantage $\to$ 策略梯度 $\to$ KL 约束，而不是证明模型推理能力提升。

推理阶段不需要 reference 或 reward，只用当前策略（argmax 或按概率采样答案）。真实系统还要考虑：生成多次的成本、奖励计算的延迟、KL/熵/学习率对稳定性的影响，以及在线 RL 与 SFT、MPO 的配比。

## 6. 关键设计取舍与常见误区

第一，offline RL 与 online RL 不同。offline RL 使用固定数据集中的偏好/奖励对，不与环境交互，成本低但可能分布外；online RL 用当前策略采样并获取奖励，能探索但需要大量生成与评估，且有 reward hacking/不稳定风险。CascadeRL 把二者级联，是工程折中，不是免费午餐。

第二，组归一化降低了“对 baseline”的方差，但依赖同组内 reward 有差异；若所有采样都对或都错，advantage 全 0，没有学习信号。可通过调整奖励、增加采样、混合不同难度样本来缓解。

第三，KL 是双刃剑。KL 太强，策略被锁在参考模型附近，RL 学不动；太弱，策略可能偏离、利用奖励漏洞。本课的 0.1 是经验系数，不能无条件照搬。

第四，熵奖励鼓励探索，但过大会让输出更随机；在分类任务上表现为“故意不自信”。在 VLM 生成任务中，还需考虑格式与内容 reward 的权重，避免只优化格式。

第五，效率优化需要看论文的模型、数据、推理部署多个层面；本课只有玩具 RL 实验，不能据此推断 InternVL 3.5 的部署成本，也不要把 0.3887 当成真实基准。此外，在线 RL 的采样本身要消耗生成算力，若 reward 由大模型或验证器给出，成本更高；训练吞吐、显存与可复现性应在同一硬件和批量下记录。

## 7. 与本课机制实验的对应

`core.py`：PolicyNet 输出 10 类 logits；grpo_loss 完成 Categorical 采样、reward、组均值/标准差、advantage、REINFORCE 损失与熵 bonus，返回总损失与平均 reward。`run.py`：evaluate 计算 loss/准确率；main 实现 stage1 warmup、before_rl、reference 冻结、stage2 的 150 步 online RL，并周期打印 reward、KL、test_acc。

结果（本地 results.md）：params=57,162；before_rl test_acc=0.3809；150 步后 0.3887；reward 0.2578–0.3594；KL 0.1575–0.3284；耗时 0.82s。可做消融：group_size 改 2/8/16，KL 系数改 0/0.05/0.5，去掉 entropy；warmup 用 0/3/6 epoch；检查 reward 全 0 时梯度是否为 0。

## 8. 自测与论文阅读提示

自测：1）offline RL 与 online RL 的区别？2）为什么需要 KL 正则？3）为什么同一张图要采 G 个动作？4）组归一化如何降方差？5）reward 恒为 0 或 1 时梯度会怎样？6）级联式 RL 相比单阶段 RL 有什么训练上的考虑？

阅读论文时，先找 CascadeRL 的定义、offline 与 online 的阶段划分和连接方式；再看奖励/验证器、训练超参与稳定性处理；最后看多图、视频、grounding 与效率章节，核对“效率”到底来自模型、数据还是部署。论文中的数值请以原文为准。论文页面：https://arxiv.org/abs/2508.18265
