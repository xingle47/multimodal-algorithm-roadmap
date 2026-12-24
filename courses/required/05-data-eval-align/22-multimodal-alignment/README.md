# 22 · 多模态对齐与偏好优化：RLHF、DPO、GRPO

> M3 · 数据、评测与对齐　｜　必修　｜　主论文：**Direct Preference Optimization: Your Language Model is Secretly a Reward Model**

> **提示**：先读完 DPO 公式和 RLHF 目标再跑 TRL；不要只照抄配置文件。

## 先修

21 · 多模态评测：指标、分层、异常样本与置信区间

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

SFT 只告诉模型“像什么答案”，对齐告诉模型“两个答案里哪个更好”。多模态模型要处理幻觉、拒答、格式、事实性和推理质量，偏好优化是把这些要求变成训练信号的核心方法。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

监督微调（SFT）只告诉模型“像什么答案”，但很多需求很难用一条标准答案表达：同一张图，两个回答都通顺，一个更忠实于图像、更少幻觉、格式更好，另一个虽然流畅却编造了细节。偏好优化要学的就是“两个回答里哪个更好”。经典路线是 RLHF：先用人或模型标注的偏好对训练奖励模型（RM），再用 PPO 在 KL 约束下优化策略。这条路线稳定但昂贵。DPO 的贡献是证明可以绕过显式奖励模型，直接用偏好对优化策略，其损失等价于一个隐式的奖励差。GRPO 则更进一步：对同一个问题采样一组回答，用组内奖励的相对大小构造优势，不需要价值网络（value model）。本课从零实现一个小型多模态 DPO：图像是合成的 $16\times16$ 色块，回答是四个等长颜色词（cyan、gold、gray、pink），策略是一个小型 CNN 图像编码器加字符级 GRU 解码器；参考模型是初始策略的冻结副本，训练只用 chosen/rejected 偏好对。学完要能回答：RLHF 中 RM、PPO、KL 各防什么；DPO 如何消掉显式 RM，隐式 reward 与 reference model 是什么；DPO 的 $\beta$、reference 和数据质量各自影响什么；GRPO 为什么不用 value model，组内归一化在优化什么；多模态偏好数据如何标注幻觉、格式和事实性；DPO 为什么会 reward hacking 或长度偏置、怎么监控；SFT、DPO、RM+PPO、GRPO 的成本与适用场景。

## 2. 前置知识

需要理解语言模型的对数概率分解：一个回答 $y=(y_1,\dots,y_T)$ 的概率是 $\prod_t \pi(y_t\mid x, y_{<t})$，$\log\pi$ 会变成逐 token 求和。需要会读 `nn.GRU`/`GRUCell` 的逐步解码、`F.log_softmax`、`logsigmoid`、`gather`、交叉熵和 KL 散度。要理解二分类的 Bradley-Terry 偏好模型：给定两个回答，偏好概率可写成 $\sigma(r(y_w)-r(y_l))$。还需要知道策略梯度/强化学习的基本词汇（策略、奖励、优势、KL 惩罚、on-policy 采样），但不要求会推 PPO。对多模态部分，要知道 VLM 的答案通常是一段文本，偏好数据可以是人工标注、模型标注或“更忠实于图像”的修正版本；本课用合成色块与等长词，是为了把视觉与语言目标、损失和 logprob 的形状看清楚。

## 3. 核心概念与公式

先看 RLHF。奖励模型 $r_\phi(x,y)$ 用偏好对训练，目标是让 chosen 的奖励高于 rejected：

$$
L_{\mathrm{RM}} = -\mathbb{E}_{(x,y_w,y_l)} \log\sigma\left(r_\phi(x,y_w) - r_\phi(x,y_l)\right)
$$

策略优化时通常加 KL 约束：

$$
\max_\pi \mathbb{E}_{y\sim\pi(\cdot\mid x)}\left[ r_\phi(x,y) - \beta\,\mathrm{KL}\left(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right) \right]
$$

其中 $\pi_{\mathrm{ref}}$ 是参考模型（一般是 SFT 模型），KL 惩罚防止策略为了拿高奖励而偏离语言分布太远，从而减少胡言乱语和 reward hacking。PPO 用来优化这个带 KL 的目标，需要采样、价值网络和裁剪等机制。

DPO 的关键推导是：上述 KL 约束下的最优策略可以写成 $\pi^*(y\mid x)\propto \pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta)$。把它反解成 $r(x,y)=\beta\log(\pi(y\mid x)/\pi_{\mathrm{ref}}(y\mid x))+\beta\log Z(x)$，再代入 Bradley-Terry 偏好目标，配分项 $Z(x)$ 在 chosen/rejected 的差中抵消，于是得到只依赖策略与参考模型 logprob 的损失：

$$
L_{\mathrm{DPO}} = -\mathbb{E}_{(x,y_w,y_l)} \log\sigma\left(\beta\left[\log\frac{\pi(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \log\frac{\pi(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right]\right)
$$

可以把括号里的量看成“隐式奖励差”：$r(x,y)=\beta\log(\pi(y\mid x)/\pi_{\mathrm{ref}}(y\mid x))$，DPO 最大化 chosen 与 rejected 的隐式奖励差。实现上，先分别算 policy 和 reference 对整段回答的 log 概率，再取差乘 $\beta$、过 logsigmoid。$\beta$ 越大，对偏离参考模型的惩罚越强、更新越保守；$\beta$ 越小越激进，更容易过拟合偏好数据或产生 hacking。

GRPO 的思路是：对每个问题从旧策略采样 $G$ 个回答 $o_1,\dots,o_G$，得到奖励 $r_i$，在组内标准化：

$$
\hat{A}_i = \frac{r_i - \mathrm{mean}(\{r_j\})}{\mathrm{std}(\{r_j\})}
$$

用 $\hat{A}_i$ 作为优势，演员-评论家框架里的 value model 就不需要了。策略比率为 $\rho_i=\pi_\theta(o_i\mid x)/\pi_{\mathrm{old}}(o_i\mid x)$，GRPO 用带裁剪的替代目标（类似 PPO）：

$$
L_{\mathrm{GRPO}} = -\mathbb{E}\left[\frac{1}{G}\sum_i \min\left(\rho_i \hat{A}_i,\ \mathrm{clip}(\rho_i,1-\varepsilon,1+\varepsilon)\hat{A}_i\right)\right] + \beta\,\mathrm{KL}(\pi_\theta\,\|\,\pi_{\mathrm{ref}})
$$

组内归一化让“好于组内平均”的回答获得正优势、低于平均的获得负优势，因此比较的是同一问题组内的相对质量。具体实现细节（如 KL 估计方式、是否加均方误差项）在不同论文/代码中略有差异，先理解“组内归一化 + 裁剪 + KL”的骨架即可。

## 4. 模型结构 / 算法流程与数据流

`impl/core.py` 里，词表由四个颜色词的所有不重复字符加上 `<bos>`(0)、`<eos>`(1) 组成，共 14 个；`encode_response` 把词编码成字符 id 再加 EOS，`build_candidate_ids` 得到 $(4,5)$ 的候选矩阵。`ImageEncoder` 用两层卷积（$16\times16\to8\times8\to4\times4$）、全局平均池化和 `Linear(32,48)` 把图像压成 48 维条件向量；`TinyCaptionLM` 把它经 $\tanh$ 作为 GRU 初始隐藏状态，输入 BOS 加目标前缀，逐字符更新 GRU，输出每个位置的 logits，模型参数量 22,142。`sequence_logprobs` 计算整段回答的 log 概率；`dpo_objective` 对 chosen 和 rejected 分别算 policy 与 reference 的 logprob，得到隐式奖励 $r_w$、$r_l$ 与 $\mathrm{margin}=r_w-r_l$，损失为 `-logsigmoid(margin).mean()`；`candidate_logprobs` 对四个候选词逐一算整句 log 概率；`evaluate_candidates` 在四个候选上做 softmax，报告准确率与“候选集上的 KL(policy||reference)”；`preference_stats` 报告 chosen 是否比 rejected 得分高。`run.py` 先用 80 步监督交叉熵在四个候选上做 warm-up，把此前随机初始化的策略拉到较高准确率；然后固定 reference 为初始模型的冻结副本（注意：不是 warm-up 后的模型），做 160 步 DPO，$\beta=0.1$，lr=3e-3；最后用固定的 256 条验证图像比较 warm-start、DPO 后准确率、偏好准确率与 KL。

## 5. 训练目标与推理流程

训练分两段。第一段是 SFT warm-up：对每张合成颜色图，把四个候选词的整句 log 概率堆成 $(B,4)$ logits，用真实颜色词的交叉熵训练 80 步。第二段是 DPO：每步采样图像、真实颜色（chosen）和一个随机错误颜色（rejected），算 `dpo_objective` 并对策略反向传播；reference 参数被冻结，只在前向中出 logprob。日志显示 DPO loss 从 0.3352 降到 0.0030，奖励 margin 从 0.9550 升到 6.0569。评估时对每个候选词单独算整句 logprob，选最大者作为预测；结果 warm_start_accuracy=1.0000、reference_accuracy=0.2383（接近四选一的随机水平）、DPO 后 accuracy=1.0000、KL 从 1.3906 变到 1.3985、偏好准确率 1.0000、chosen 与 rejected 的 logprob 差 66.8449。要读懂这些数字：warm-up 已经把准确率推到上限，所以 DPO 的可见收益主要体现在 margin 继续变大，而不是 accuracy；reference 是随机初始化的模型，因此 KL 绝对值很大，而且这里的 KL 是在四个候选词的分布上算的，不是逐 token 的全文 KL；候选词等长，所以本实验没有检验长度偏置。`impl/results.md` 也明确写了“指标仅用于验证 DPO 机制，不代表真实 VLM 对齐效果”。

## 6. 关键设计取舍与常见误区

第一，RLHF 的 RM 容易学错，PPO 又难调：KL 约束是防止策略“钻奖励模型空子”的关键，但 KL 系数太大会抑制优化、太小会崩坏。第二，DPO 的优势是省掉在线采样和 RM，但它仍然需要一个 reference，且损失完全由偏好数据驱动；如果 chosen/rejected 标反、答案质量差，DPO 会忠实优化错误偏好。第三，$\beta$ 与 reference 的选择很关键：$\beta$ 越大越接近 reference，学习保守；$\beta$ 越小越激进。真实实践中 reference 通常是 SFT 模型，本课为了看清“初始差异”用了初始模型，KL 的绝对值会偏大，不能直接类比。第四，DPO 可能 reward hacking：策略学到的是“偏好对中相对更好的模式”，不一定是真实正确性；常见表现为变长、重复、格式堆砌或迎合 judge。监控应包括长度分布、KL、reward margin、人工抽查和独立评测。第五，多模态偏好数据要标注“视觉忠实性”：回答是否引用了图像中真实存在的物体、是否编造了看不见的内容、是否把 OCR/图表数字读错、格式是否符合要求。只标“流畅/有用”无法训练出低幻觉模型。第六，GRPO 省掉 value model，但仍要采样一组回答并计算奖励，适合有可验证奖励（如数学答案对错）或可打分奖励的场景；没有可靠奖励时，组内归一化只是在优化噪声。第七，SFT 成本最低但只学模仿；DPO 需要偏好对且只做离线优化；RM+PPO 成本最高但能在线探索；GRPO 通过组采样减少 critic，但仍比 SFT 贵。第八，本课的候选词等长、类别只有 4 个，无法观察长度偏置、拒答、复杂幻觉和多模态格式问题，结论不能外推。

## 7. 与本课机制实验的对应

`impl/core.py` 的函数与机制一一对应：`build_vocab`、`encode_response`、`build_candidate_ids` 负责把偏好数据变成可计算的 token 序列；`ImageEncoder`、`TinyCaptionLM` 是图像条件的字符级策略；`sequence_logprobs` 是“整段回答 logprob”的数值基础；`dpo_objective` 是 DPO 损失与隐式 reward margin；`candidate_logprobs` 与 `evaluate_candidates` 用于四个候选上的准确率和 KL；`preference_stats` 用于 chosen/rejected 的偏好准确率。`impl/run.py` 的流程是 SFT warm-up（80 步）$\to$ 冻结 reference $\to$ DPO（160 步、$\beta=0.1$）$\to$ 固定验证集评估，并打印 loss、margin、accuracy、KL、偏好准确率。`impl/results.md` 给出了完整数值（loss $0.3352\to0.0030$、margin $0.9550\to6.0569$、warm_start 与 DPO 后 accuracy 均为 1.0、reference accuracy 0.2383、KL $1.3906\to1.3985$）。最值得保存的“失败样例/反例”是本课准确率已经饱和，DPO 只能观察 margin，无法说明泛化变好；另一个是 reference 取初始模型导致 KL 失去“接近 SFT 模型”的通常解释。若要贴近真实 VLM，应把 reference 换成 SFT 后模型、准备含幻觉与拒答的偏好对，并记录长度与独立评测。

## 8. 自测与论文阅读提示

合上讲义回答 README 的七个问题，并手写一遍 DPO 损失：先算 policy 和 reference 对 chosen/rejected 的整段 logprob，再算隐式奖励差。然后读 DPO（arXiv:2305.18290），重点看 KL 约束下的最优策略推导、Bradley-Terry 如何消掉配分函数、$\beta$ 的作用；再读 RLHF（arXiv:2203.02155）理解 RM 与 PPO，读 LLaVA-RLHF（arXiv:2309.14525）和 RLHF-V（arXiv:2312.17120）看多模态偏好数据如何标注幻觉与修正，读 DeepSeekMath（arXiv:2402.03300）和 DeepSeek-R1（arXiv:2501.12948）理解 GRPO 的组内归一化与奖励设计。自测时要能解释：为什么 DPO 不需要显式 RM；reference 和 $\beta$ 对行为的影响；GRPO 为什么能去掉 value model；多模态偏好数据中“视觉忠实”如何定义；如何用长度、KL、margin、独立人工抽查监控 reward hacking。可以动手做两个小实验：把 $\beta$ 改成 0.01/0.5 观察 KL 与 margin；把偏好对故意标反，观察 DPO 是否“学坏”，从而理解数据质量对对齐的决定作用。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Direct Preference Optimization: Your Language Model is Secretly a Reward Model
- 作者：Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn
- 发表：NeurIPS 2023（2023）
- arXiv：<https://arxiv.org/abs/2305.18290>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only multimodal-alignment --papers`）

### 1. 研究背景与问题

让语言模型“对齐”人类偏好，传统路线是 RLHF：先收集偏好对，训练一个奖励模型（reward model, RM），再用带 KL 约束的强化学习（通常是 PPO）优化策略。这条路线有效但代价大：要训练 RM、要在训练中在线采样、要维护价值网络或裁剪等 RL 超参数，调参敏感，且奖励模型本身会被“钻空子”。同时，监督微调（SFT）只能模仿一条标准答案，难以表达“两个回答都通顺，但一个更忠实、更符合偏好”这样的成对偏好。

DPO 要回答的问题有两个：偏好数据能否直接用来优化语言模型，而不必显式训练 RM 再做 RL？经典 RLHF 目标中的“KL 约束 + 奖励最大化”在最优解处与策略概率之间是否存在简单的对应关系，从而可以把偏好学习改写成一项分类式损失？如果成立，对齐就可以像 SFT 一样用监督损失来做，更稳定、更便宜。

### 2. 核心贡献

第一，理论上证明：对带 KL 正则的奖励最大化目标，其最优策略有闭式解；反过来，可以把这个目标里难以得到的奖励函数写成“策略与参考策略的概率比的对数”加一个与 $y$ 无关的项。第二，把这一式子代入 Bradley-Terry 偏好模型，配分项在 chosen/rejected 的差值中抵消，从而得到只依赖策略和参考模型 log 概率的 DPO 损失；不需要显式 RM，也不需要在线 RL 采样。第三，给出“隐式奖励”的视角与直观梯度分析：每个回答都有一个可解析写出的、随训练变化的隐式奖励，DPO 的损失就是在比较同一问题下两个回答的隐式奖励差。第四，在情感控制、摘要和单轮对话三类任务上做实验，报告 DPO 与基于 PPO 的 RLHF 相当甚至更好，同时训练更简单、更稳定，对超参数更宽容。第五，论文公开了这一简洁配方，使其成为后续语言模型与多模态模型偏好对齐的常用基线。

### 3. 方法与结构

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

### 4. 数据、训练与实验设置

训练数据是成对偏好数据，每条为 (prompt, chosen, rejected)。论文在三个任务上做实验：情感控制（用 IMDb 评论与正负情感前缀构造偏好）、摘要（Reddit TL;DR 帖子与参考摘要/偏好对）、单轮对话（Anthropic Helpful and Harmless 偏好数据）。这些任务的输入类型分别是带属性控制的文本生成、长文本摘要与对话回答，能覆盖不同风格与长度的偏好。

训练设置上，策略从 SFT 模型初始化，参考模型是它的冻结副本；用 DPO 损失做监督式优化，不需要 PPO 的采样、奖励模型或价值函数，采用常规的 AdamW 类优化器即可。评测方式包括：情感控制用自动分类器判断回答是否符合目标情感；摘要和对话用 GPT-4 等作为裁判比较不同方法生成的回答（胜率对比），并辅以人工检查。对照基线包括 SFT、基于 RM + PPO 的 RLHF、以及不同偏好数据/参考模型设置；为了公平比较，不同方法使用相同的数据和评测。论文还做了对 $\beta$、参考模型、偏好数据来源与 answer 长度的消融与讨论。

### 5. 主要结果与证据

第一，在情感控制任务上，DPO 能有效地把生成向目标情感移动，达到与基于 PPO 的 RLHF 相当或更好的水平，同时训练过程更稳定；这说明“用分类式损失做偏好对齐”在控制类任务上可行。第二，在摘要任务上，用 GPT-4 作为裁判比较时，DPO 与 PPO-RLHF 的胜率接近，且 DPO 不需要奖励模型与在线采样，训练成本更低。第三，在单轮对话任务上，DPO 同样取得与 PPO 可比的结果，论文据此认为 DPO 在这些任务上“匹配或超过”当时基于 PPO 的 RLHF。第四，论文展示了 DPO 的隐式奖励视角：可以给每个回答算出 $\hat{r}(x,y)$，这既解释了损失在做什么，也让分析偏好排序与训练动态更直接。第五，消融表明结果对参考模型、$\beta$ 和偏好数据质量都敏感；DPO 并不是“免费涨点”，而是把对齐问题重新表述为一个可在固定离线数据上优化的监督问题。

需要强调，论文实验以文本任务为主、模型规模有限；它证明的是 DPO 在“这三类任务 + 所用人/模型偏好数据”上与 RLHF 竞争的能力，而不是在所有模态和所有任务上一定更优。论文对 DPO 的局限性也做了讨论。

### 6. 局限与影响

局限方面：其一，DPO 完全在离线偏好数据上优化，没有在线探索，分布偏移下策略可能放大偏好数据中未覆盖的偏差；其二，它对偏好数据的噪声和标错很敏感，因为损失会忠实优化被标注的偏好；其三，Bradley-Terry 偏好模型假设偏好的传递性，而人类偏好并不总满足；其四，$\beta$ 与参考模型的选择会显著影响行为，过大过小都不好调；其五，DPO 缺少显式的奖励校准与约束，可能产生 reward hacking 的变体（如长度膨胀、格式迎合），需要独立评测和监控；其六，原始实验规模与任务范围有限，难直接外推到多模态问答或超长上下文。论文本身也指出 DPO 与 PPO 的对比仍受数据与评测方式限制。

影响方面：DPO 让偏好对齐从“RL 工程”变成“监督学习式的损失”，大幅降低了复现与迭代成本，随后成为开源 LLM 与 VLM 对齐的常用方法，并衍生出大量变体（如 IPO、KTO、ORPO、SimPO 等）以及围绕 DPO 过拟合、长度偏置与数据质量的研究。在多模态场景，DPO 被用于抑制幻觉、提升视觉忠实性和指令遵循，其关键仍是高质量的偏好对标注与稳健的评测。论文提出的“隐式奖励”和“从 RLHF 目标反解奖励”的思路也影响了后续偏好优化理论。

### 7. 阅读路线与思考题

建议阅读顺序：先读引言对 RLHF 流程与成本问题的描述，再读第 2 节从 KL 约束目标到闭式最优策略、再到 Bradley-Terry 代入消掉配分函数的推导，随后读第 3 节的 DPO 损失与梯度分析，最后读第 5 节三类任务的实验与消融。推导部分建议自己按步骤重写一遍，尤其注意 $Z(x)$ 为何不依赖 $y$。

思考题：为什么 DPO 不需要显式奖励模型？配分项 $Z(x)$ 为什么在偏好差中抵消？隐式奖励 $\hat{r}$ 的物理意义是什么？$\beta$ 与参考模型如何影响优化强度？DPO 的梯度权重 $\sigma(\hat{r}_l-\hat{r}_w)$ 意味着什么？DPO 为什么可能在离线数据上 reward hacking，如何用长度分布、KL、reward margin 和独立评测监控？多模态偏好数据应怎样标注“视觉忠实性”与幻觉？与 PPO/GRPO 相比，DPO 的成本与适用场景有何不同？

先回答课程 README 中的问题，再把关键公式、数据流和实验对应到 `impl/`。扩展论文、官方代码和更多资料见课程 README 的“扩展论文”和“官方资源”。

## 扩展论文

- [Training language models to follow instructions with human feedback (2203.02155)](https://arxiv.org/abs/2203.02155)
- [LLaVA-RLHF: Aligning LMMs with Human Preferences (2309.14525)](https://arxiv.org/abs/2309.14525)
- [RLHF-V: Towards Trustworthy MLLMs via Behavior Alignment from Fine-grained Correctional Human Feedback (2312.17120)](https://arxiv.org/abs/2312.17120)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (2402.03300)](https://arxiv.org/abs/2402.03300)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (2501.12948)](https://arxiv.org/abs/2501.12948)

## 官方资源

- [TRL（DPO/PPO 等训练器）](https://github.com/huggingface/trl)
- [LLaVA-RLHF 官方仓库](https://github.com/llava-rlhf/LLaVA-RLHF)

## 学习仓库与补充资料

- [Hugging Face TRL 文档](https://huggingface.co/docs/trl/index)
- [LLaVA-RLHF 项目](https://llava-rlhf.github.io/)
- [DeepSeekMath / GRPO 实现讨论](https://github.com/deepseek-ai/DeepSeek-Math)

## 读完要能回答

1. RLHF 的 reward model、PPO 和 KL 约束各在防止什么问题？
2. DPO 如何消掉显式 reward model？它的隐式 reward 和 reference model 是什么？
3. DPO 的 β、reference model 和 chosen/rejected 数据质量分别影响什么？
4. GRPO 为什么不用 value model？组内归一化在优化什么？
5. 多模态偏好数据里，视觉幻觉、格式和事实性如何标注？
6. 为什么 DPO 可能 reward hacking 或产生长度偏置？怎样监控？
7. SFT、DPO、RM+PPO、GRPO 的成本和适用场景有什么不同？

## 机制实验（本地可跑）

从零实现 DPO loss、reward margin 和 reference logprob 计算；用一个小 LM 在合成的偏好对上训练若干步，检查 chosen/rejected margin、KL 和长度变化。再用 toy multimodal 数据构造“更忠实于图像”的偏好对，验证数据错误会怎样污染目标。

## 真实任务（作品集）

用 TRL 在一个 0.5B-3B VLM 上做 LoRA-DPO：准备 200-500 对偏好样本，比较 SFT 与 DPO 的 win rate、幻觉率、拒答率、长度和 p95 延迟；保留失败案例和 judge 抽查。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：21 · 多模态评测：指标、分层、异常样本与置信区间](../21-multimodal-evaluation/README.md) · [下一站：23 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance →](../../../electives/01-generation/23-diffusion-models/README.md)
