# 多模态对齐与偏好优化：RLHF、DPO、GRPO · 原始论文详解

- 标题：Direct Preference Optimization: Your Language Model is Secretly a Reward Model
- 作者：Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn
- 发表：NeurIPS 2023（2023）
- arXiv：<https://arxiv.org/abs/2305.18290>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only multimodal-alignment --papers`）

## 1. 研究背景与问题

让语言模型“对齐”人类偏好，传统路线是 RLHF：先收集偏好对，训练一个奖励模型（reward model, RM），再用带 KL 约束的强化学习（通常是 PPO）优化策略。这条路线有效但代价大：要训练 RM、要在训练中在线采样、要维护价值网络或裁剪等 RL 超参数，调参敏感，且奖励模型本身会被“钻空子”。同时，监督微调（SFT）只能模仿一条标准答案，难以表达“两个回答都通顺，但一个更忠实、更符合偏好”这样的成对偏好。

DPO 要回答的问题有两个：偏好数据能否直接用来优化语言模型，而不必显式训练 RM 再做 RL？经典 RLHF 目标中的“KL 约束 + 奖励最大化”在最优解处与策略概率之间是否存在简单的对应关系，从而可以把偏好学习改写成一项分类式损失？如果成立，对齐就可以像 SFT 一样用监督损失来做，更稳定、更便宜。

## 2. 核心贡献

第一，理论上证明：对带 KL 正则的奖励最大化目标，其最优策略有闭式解；反过来，可以把这个目标里难以得到的奖励函数写成“策略与参考策略的概率比的对数”加一个与 $y$ 无关的项。第二，把这一式子代入 Bradley-Terry 偏好模型，配分项在 chosen/rejected 的差值中抵消，从而得到只依赖策略和参考模型 log 概率的 DPO 损失；不需要显式 RM，也不需要在线 RL 采样。第三，给出“隐式奖励”的视角与直观梯度分析：每个回答都有一个可解析写出的、随训练变化的隐式奖励，DPO 的损失就是在比较同一问题下两个回答的隐式奖励差。第四，在情感控制、摘要和单轮对话三类任务上做实验，报告 DPO 与基于 PPO 的 RLHF 相当甚至更好，同时训练更简单、更稳定，对超参数更宽容。第五，论文公开了这一简洁配方，使其成为后续语言模型与多模态模型偏好对齐的常用基线。

## 3. 方法与结构

从标准 RLHF 目标出发：在给定 prompt $x$ 与回答 $y$ 上，最大化期望奖励并保持策略不偏离参考模型：

$$
\max_{\pi_\theta}\ \mathbb{E}_{x\sim\mathcal{D},\ y\sim\pi_\theta(\cdot\mid x)}\left[r(x,y)\right]-\beta\,\mathrm{KL}\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right)
$$

其中 $\pi_{\mathrm{ref}}$ 通常是 SFT 模型，$\beta$ 控制对参考模型的偏离。该目标的最优策略是

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp\left(\frac{r(x,y)}{\beta}\right)
$$

反解出奖励：

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x)
$$

这里 $Z(x)=\sum_y \pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)$ 只依赖 $x$，因此当把奖励代入偏好模型时它会被消掉。Bradley-Terry 模型给出偏好概率

$$
P(y_w\succ y_l\mid x)=\sigma\left(r(x,y_w)-r(x,y_l)\right)
$$

将上面的隐式奖励代入并用最大化似然训练策略，得到 DPO 损失：

$$
\mathcal{L}_{\mathrm{DPO}}(\theta)=-\mathbb{E}_{(x,y_w,y_l)}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
$$

其中 $y_w$ 是被偏好的回答、$y_l$ 是被拒绝的回答，$\log\pi(y\mid x)$ 是整段回答每个 token 对数概率之和。可以定义隐式奖励 $\hat{r}(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$，DPO 损失就是在最大化 $\hat{r}(x,y_w)-\hat{r}(x,y_l)$ 的对数似然。

数据流很简单：对每个偏好元组 $(x,y_w,y_l)$，分别用当前策略和冻结的参考模型计算两条回答的整段对数概率，取差值，过 logistic 并用梯度更新策略；参考模型始终冻结，只在损失中出现。等价地，DPO 相当于用一个“可微的隐式奖励模型”做 Bradley-Terry 训练，但没有单独的 RM 参数、没有采样、没有价值网络。对损失求梯度可知

$$
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}=-\beta\,\mathbb{E}\left[\sigma\left(\hat{r}(x,y_l)-\hat{r}(x,y_w)\right)\left(\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\right)\right]
$$

权重 $\sigma(\hat{r}_l-\hat{r}_w)$ 在模型把偏好判反时更大，因此训练会自动更关注当前分错的偏好对。$\beta$ 越大越贴近参考模型、更新越保守；越小越激进，也越容易利用偏好数据中的伪规律。

## 4. 数据、训练与实验设置

训练数据是成对偏好数据，每条为 (prompt, chosen, rejected)。论文在三个任务上做实验：情感控制（用 IMDb 评论与正负情感前缀构造偏好）、摘要（Reddit TL;DR 帖子与参考摘要/偏好对）、单轮对话（Anthropic Helpful and Harmless 偏好数据）。这些任务的输入类型分别是带属性控制的文本生成、长文本摘要与对话回答，能覆盖不同风格与长度的偏好。

训练设置上，策略从 SFT 模型初始化，参考模型是它的冻结副本；用 DPO 损失做监督式优化，不需要 PPO 的采样、奖励模型或价值函数，采用常规的 AdamW 类优化器即可。评测方式包括：情感控制用自动分类器判断回答是否符合目标情感；摘要和对话用 GPT-4 等作为裁判比较不同方法生成的回答（胜率对比），并辅以人工检查。对照基线包括 SFT、基于 RM + PPO 的 RLHF、以及不同偏好数据/参考模型设置；为了公平比较，不同方法使用相同的数据和评测。论文还做了对 $\beta$、参考模型、偏好数据来源与 answer 长度的消融与讨论。

## 5. 主要结果与证据

第一，在情感控制任务上，DPO 能有效地把生成向目标情感移动，达到与基于 PPO 的 RLHF 相当或更好的水平，同时训练过程更稳定；这说明“用分类式损失做偏好对齐”在控制类任务上可行。第二，在摘要任务上，用 GPT-4 作为裁判比较时，DPO 与 PPO-RLHF 的胜率接近，且 DPO 不需要奖励模型与在线采样，训练成本更低。第三，在单轮对话任务上，DPO 同样取得与 PPO 可比的结果，论文据此认为 DPO 在这些任务上“匹配或超过”当时基于 PPO 的 RLHF。第四，论文展示了 DPO 的隐式奖励视角：可以给每个回答算出 $\hat{r}(x,y)$，这既解释了损失在做什么，也让分析偏好排序与训练动态更直接。第五，消融表明结果对参考模型、$\beta$ 和偏好数据质量都敏感；DPO 并不是“免费涨点”，而是把对齐问题重新表述为一个可在固定离线数据上优化的监督问题。

需要强调，论文实验以文本任务为主、模型规模有限；它证明的是 DPO 在“这三类任务 + 所用人/模型偏好数据”上与 RLHF 竞争的能力，而不是在所有模态和所有任务上一定更优。论文对 DPO 的局限性也做了讨论。

## 6. 局限与影响

局限方面：其一，DPO 完全在离线偏好数据上优化，没有在线探索，分布偏移下策略可能放大偏好数据中未覆盖的偏差；其二，它对偏好数据的噪声和标错很敏感，因为损失会忠实优化被标注的偏好；其三，Bradley-Terry 偏好模型假设偏好的传递性，而人类偏好并不总满足；其四，$\beta$ 与参考模型的选择会显著影响行为，过大过小都不好调；其五，DPO 缺少显式的奖励校准与约束，可能产生 reward hacking 的变体（如长度膨胀、格式迎合），需要独立评测和监控；其六，原始实验规模与任务范围有限，难直接外推到多模态问答或超长上下文。论文本身也指出 DPO 与 PPO 的对比仍受数据与评测方式限制。

影响方面：DPO 让偏好对齐从“RL 工程”变成“监督学习式的损失”，大幅降低了复现与迭代成本，随后成为开源 LLM 与 VLM 对齐的常用方法，并衍生出大量变体（如 IPO、KTO、ORPO、SimPO 等）以及围绕 DPO 过拟合、长度偏置与数据质量的研究。在多模态场景，DPO 被用于抑制幻觉、提升视觉忠实性和指令遵循，其关键仍是高质量的偏好对标注与稳健的评测。论文提出的“隐式奖励”和“从 RLHF 目标反解奖励”的思路也影响了后续偏好优化理论。

## 7. 阅读路线与思考题

建议阅读顺序：先读引言对 RLHF 流程与成本问题的描述，再读第 2 节从 KL 约束目标到闭式最优策略、再到 Bradley-Terry 代入消掉配分函数的推导，随后读第 3 节的 DPO 损失与梯度分析，最后读第 5 节三类任务的实验与消融。推导部分建议自己按步骤重写一遍，尤其注意 $Z(x)$ 为何不依赖 $y$。

思考题：为什么 DPO 不需要显式奖励模型？配分项 $Z(x)$ 为什么在偏好差中抵消？隐式奖励 $\hat{r}$ 的物理意义是什么？$\beta$ 与参考模型如何影响优化强度？DPO 的梯度权重 $\sigma(\hat{r}_l-\hat{r}_w)$ 意味着什么？DPO 为什么可能在离线数据上 reward hacking，如何用长度分布、KL、reward margin 和独立评测监控？多模态偏好数据应怎样标注“视觉忠实性”与幻觉？与 PPO/GRPO 相比，DPO 的成本与适用场景有何不同？

先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`。扩展论文、官方代码和更多资料见课程 README 的“扩展论文”和“官方资源”。
