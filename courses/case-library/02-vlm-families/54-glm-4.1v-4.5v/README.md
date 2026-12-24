# 54 · GLM-4.1V / GLM-4.5V

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning**

## 先修

无

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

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

这条线强调可扩展的强化学习和多模态推理，适合关注 VLM 的 reasoning、GUI Agent、grounding 方向。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

GLM-4.1V-Thinking 与 GLM-4.5V 关注可扩展强化学习下的多模态推理与通用性。RLCS（Reinforcement Learning with Curriculum Sampling）把任务按难度排序，先用容易的任务建立策略，再逐步加入更难的类别，缓解一开始奖励稀疏、梯度方差大的问题。README 要能回答：GLM-4.1V-Thinking 与 4.5V 的定位差异；课程式 RL 如何安排难度；多模态 reward 如何设计、会不会只奖励格式而非内容；GUI Agent、grounding、OCR 如何统一；reasoning 质量与延迟如何权衡。

机制实验用 CIFAR 小策略网络实现教学版：监督 warmup $\to$ 用类别平均 loss 排难度 $\to$ 分 4 个 curriculum stage 逐步开放类别 $\to$ 每步采 $G=4$ 个动作做策略梯度并加 KL。

## 2. 前置知识

策略梯度/REINFORCE、组采样与 advantage 归一化；KL 散度、参考模型；熵；课程学习；交叉熵与类别平均 loss；scatter_add_、采样与 mask；多模态任务（OCR、grounding、GUI Agent）的基本含义。前置定义：策略 $\pi_\theta(a\mid x)$；reward $r$；损失 $L=-\sum A\cdot\log\pi$；$\mathrm{KL}(\pi\,\|\,\pi_{\mathrm{ref}})$；课程学习是在训练过程中改变样本难度分布，而不是改模型结构。

## 3. 核心概念与公式

类别难度：对每个类 $c$，$d_c=\frac{1}{n_c}\sum_{i:y_i=c} \mathrm{CE}(f_\theta(x_i),y_i)$，也就是监督模型在每类上的平均 loss；loss 越低越“容易”。按 $d_c$ 升序得到课程顺序，本课顺序是 automobile, dog, ship, truck, airplane, frog, bird, deer, horse, cat。每个阶段活跃类别数依次为 4、6、8、10，每个 50 步。

课程采样：stage $s$ 只在 $A_s$ 类内采样 $(x,y)$，用 sample_active 过滤（torch.isin）后放回抽样；注意评估仍在全部 10 类上做，所以早期阶段准确率会“掉”，因为模型还没学所有类。策略梯度仍用组归一化：$G=4$ 个采样动作，$r_g=\mathbf{1}[a_g=y]$，$A_g=(r_g-\mu)/\sigma$，$L_{\mathrm{pg}}=-\frac{1}{BG}\sum A_g\log\pi(a_g\mid x)$，加 entropy 0.01；KL 系数 0.1 拉向 warmup 参考模型。

reward 设计：本课 reward 只有“答案是否正确”的 0/1，简单但忽略了格式、推理步骤和部分正确；真实多模态 RL 常用多任务验证器/奖励模型，对不同任务分别判定，还要防止模型靠固定格式、套话或表面模式骗取奖励。判断 reward 好坏的标准是“与真实任务目标一致、难以被投机、方差可接受”。

## 4. 模型结构 / 算法流程与数据流

PolicyNet 与 53 课相同结构：卷积 + BN/ReLU + GAP + $\mathrm{Linear}(D,10)$，57,162 参数。`run.py`：先 5 个 epoch 监督 warmup（手动分批，batch 64，AdamW lr=2e-3）；用 class_mean_loss 计算每类平均 loss 并用 argsort 得到课程顺序；deepcopy 冻结 reference；RL 阶段 4 个 stage，每 stage 50 步，每步 sample_active 取 batch 32，前向得 logits $(B,10)$，grpo_loss 得策略损失与平均 reward，再算 KL，总损失 backward；每个 stage 结束打印 reward 与全测试集准确率。

数据形状：图像 $(B,3,32,32)$ $\to$ logits $(B,10)$；group 采样展开为 $(G,B)$；KL 项为标量。真实 GLM 的多模态 RL 需要一个能处理多种任务的 reward/verifier 系统（课程材料提到 glmv_reward）；GUI/grounding/OCR 的答案格式、坐标与文本判定各不相同，需要统一接口与任务权重。

## 5. 训练目标与推理流程

supervised warmup 5 epochs 后 test_acc=0.3379。课程顺序与类别平均 loss（本地 results.md）为 automobile 0.890、dog 1.181、ship 1.305、truck 1.640、airplane 1.662、frog 1.676、bird 1.774、deer 1.812、horse 1.826、cat 2.087。RLCS 后最终 test_acc=0.3789，耗时 0.97s；四个 stage 末的 test_acc 依次是 0.2461、0.3379、0.3594、0.3789。stage1 准确率低于 warmup，是只训练 4 个容易类的预期结果；加入更多类后回升并超过 warmup。

推理时用当前策略 argmax（或带温度采样）输出答案；真实 thinking 模型还可以选择不同长度的推理路径。更长的思考通常给复杂任务更多计算、可能提升正确率，但增加 token 与延迟；不能简单认为“越深越好”，也不能用本课分类实验验证 thinking 的能力。

## 6. 关键设计取舍与常见误区

第一，课程不是“先易后难就万事大吉”。早期只训练子集，会使模型在其他类上退化，所以必须逐步开放并在最后覆盖完整任务；难度顺序也最好根据模型当前表现动态更新，而不是一次静态划分。本课用监督 loss 近似难度，是简单的代理。课程采样也不是把任务本身改简单，而是在训练分布上做调度；评估分布不变时，早期准确率下降正是这种分布偏移的直接体现，应在每个阶段用同一评估集与多个随机种子比较，避免把阶段波动误读为算法收益。

第二，reward 质量比 RL 算法更关键。只用 0/1 正确性，信号稀疏；若任务允许部分得分，可设计更细的奖励，但要防止 reward hacking。对 OCR、grounding、GUI 这类任务，验证器要正确处理坐标、文本匹配与格式；只看最终字符串或不看内容会奖励格式而非能力。

第三，KL 与熵的权衡与 53 课相同：KL 太强学不动，太弱偏离/不稳定；熵太小探索不足，太大输出随机。warmup 后的 reference 是一个合理的锚点，但不能保证始终最优。

第四，RLCS 不是监督微调（SFT）的替代。SFT 给正确标签、直接最大化似然；RLCS 让模型自己采样并用 reward 调整。两者通常结合：先 SFT/warmup 建立基本能力，再用 RL 优化；数据质量和任务覆盖决定上限。

第五，GLM-4.1V-Thinking 与 4.5V 的定位不同（思考/推理与通用 VLM），比较时要看模型规模、数据、是否启用 thinking、推理预算等；本课机制只验证了 curriculum+policy gradient+KL 的 toy 路径，不能据此给出两个模型的真实能力结论。

## 7. 与本课机制实验的对应

函数对应：PolicyNet 输出 logits；grpo_loss 做组归一化策略梯度与熵；class_mean_loss 用训练集交叉熵估计类别难度；sample_active 只从当前课程活跃类采样；evaluate 在完整测试集上算准确率。`run.py` 串联 warmup、排序、四个 stage、KL 正则与评估。

结果（本地 results.md）：params=57,162；warmup 后 0.3379；RLCS 最终 0.3789；四个 stage 的 reward 依次是 0.4219、0.5234、0.3984、0.2734；test_acc 依次 0.2461、0.3379、0.3594、0.3789。可做消融：把阶段类别数改成 $2\to4\to6\to8\to10$ 或直接全 10 类；按随机顺序而非 loss 排序；去掉 KL；加大 group_size；观察课程是否仍带来收益。

## 8. 自测与论文阅读提示

自测：1）为什么把任务按难度排序有助于 RL？2）从 4 类突然加 10 类会遇到什么困难？3）组内归一化有什么作用？4）KL 过强/过弱会怎样？5）多模态 reward 为什么不能只看答案字符串？6）RLCS 与 SFT 的区别是什么？

阅读论文时先确认 4.1V-Thinking 与 4.5V 的定位和模型配置；再读 RLCS 的课程构建、难度排序与采样策略；重点看 reward 系统如何覆盖 GUI、grounding、OCR 等任务，以及如何避免 reward hacking；最后看 thinking 模式的质量—时延权衡与评测设置。论文中的数字请核对原文。论文页面：https://arxiv.org/abs/2507.01006

## 原始论文

- **标题**：GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
- **作者**：GLM-V Team（Zhipu AI / Z.ai）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2507.01006](https://arxiv.org/abs/2507.01006)
- **PDF**：[arxiv.org/pdf/2507.01006](https://arxiv.org/pdf/2507.01006)

## 官方资源

- [官方代码（zai-org/GLM-V）](https://github.com/zai-org/GLM-V)
- [官方权重（GLM-4.1V-9B-Thinking）](https://huggingface.co/zai-org/GLM-4.1V-9B-Thinking)
- [官方权重（GLM-4.5V）](https://huggingface.co/zai-org/GLM-4.5V)

## 学习仓库与补充资料

- [GLM-V 官方 README 与 GUI Agent 示例](https://github.com/zai-org/GLM-V)
- [GLM-V 多模态示例](https://github.com/zai-org/GLM-V/tree/main/examples)

## 读完要能回答

1. GLM-4.1V-Thinking 与 GLM-4.5V 的定位有什么差别？
2. 课程式强化学习（curriculum RL）如何安排训练难度？
3. 多模态 RL 的 reward 如何设计？会不会奖励到格式而不是内容？
4. GUI Agent、grounding、OCR 任务如何统一到同一个模型？
5. reasoning 模式带来的质量提升与延迟代价如何权衡？

## 机制实验（本地可跑）

在 5090 上加载 GLM-4.1V-9B-Thinking（优先量化）做图表推理和 OCR；记录 thinking 输出长度、显存和延迟，并与 Qwen2.5-VL-7B 在同 20 条样本上对比。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：53 · InternVL 3.5](../53-internvl-3.5/README.md) · [下一站：55 · MiniCPM-V →](../55-minicpm-v/README.md)
