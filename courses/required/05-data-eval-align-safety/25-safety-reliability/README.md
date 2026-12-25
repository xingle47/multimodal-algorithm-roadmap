# 25 · 安全、可靠性与可解释性

> M3 · 数据、评测、对齐与安全　｜　必修　｜　主论文：**Evaluating Object Hallucination in Large Vision-Language Models**

> **提示**：本课机制实验使用合成物体出现矩阵和极小 MLP，不是真实 VLM，也不是 POPE 论文数值的复现；真实模型实验见 real_practice。

## 先修

23 · 多模态评测：指标、分层、异常样本与置信区间、24 · 多模态对齐与偏好优化：RLHF、DPO、GRPO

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

VLM 能生成流畅文本，不等于它能被信任。POPE 把对象幻觉评测改写成稳定的 yes/no 探测，是理解幻觉、yes 偏差、负采样与评测可复现性的入口；本课进一步把校准与不确定性、拒答、红队/越狱、偏见/隐私/许可和可解释性串成安全可靠性的完整框架。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

视觉语言模型（VLM）可以把图像转成描述、回答视觉问题并完成复杂推理，但“看起来会说”不等于“可以信任”。一个模型可能把不存在的物体说成存在（对象幻觉），可能在不确定时仍然给出高置信度答案，可能被一句诱导性提示带着走，也可能在安全策略上被越狱、在人群中表现不均、泄露隐私，或用未经许可的数据与模型提供服务。本课讨论的是 **VLM 的安全、可靠性与可解释性**：前者关心“会不会造成伤害、如何治理”，中间关心“答得稳不稳、知不知道自己可能错”，后者关心“我们能否理解和审计它的判断依据”。

本课用 **POPE**（Polling-based Object Probing Evaluation）作为可靠性的锚点。POPE 不要求模型写长段落，而是反复问 “Is there a {object} in the image?” 让模型回答 Yes/No。这样把开放生成评测变成封闭的二分类，能稳定地测量对象幻觉，也能通过三种负采样暴露出模型对常见物体与共现先验的依赖。学完本课，应能回答：为什么自由生成指标不稳定；POPE 如何构造正负问题；accuracy、precision、recall、F1、yes 比例与幻觉率分别意味着什么；为什么校准和拒答是可靠性的重要组成；红队/越狱、偏见、隐私/许可和可解释性又各自在什么位置。本课不把 POPE 当作完整的安全评估，而是把它当作观察“可靠性—安全—解释”三者联系的一个可操作入口。

## 2. 前置知识

需要先修 `multimodal-evaluation` 与 `multimodal-alignment`：前者提供数据集划分、混淆矩阵、precision/recall/F1、评测协议与数据污染等概念；后者提供 VLM 的基本结构（视觉编码器、跨模态对齐、语言模型）以及视觉指令微调、SFT/RLHF 等训练背景。数学上需要条件概率、贝叶斯公式、随机变量期望、logistic 函数与 softmax；知道 $p=\sigma(z)=1/(1+e^{-z})$ 的含义即可。还需要理解“训练集上拟合、独立校准集上选超参数、测试集上只报一次结果”的评测纪律。安全与对齐方面的先验知识有帮助但不是必需：红队、越狱、公平性与隐私会在本课给出最小必要定义。

## 3. 核心概念与公式

### 3.1 对象幻觉与二分类探测

对象幻觉指模型生成或认可了图像中不存在的物体。按粒度可以分对象、属性、数量、关系、事件等层次；POPE 只研究最粗的**对象级**幻觉。设图像为 $x$，真实物体集合为 $G_x$，候选物体集合为 $\mathcal{O}$，对物体 $o$ 定义标签 $y=1$ 当且仅当 $o\in G_x$。模型在问题 $q(x,o)$ 下输出 Yes 的概率为 $p_o$。把 Yes 当作正预测，可以得到混淆矩阵：

$$
TP=\sum_i \mathbf{1}[\hat y_i=1,y_i=1],\quad
FP=\sum_i \mathbf{1}[\hat y_i=1,y_i=0],
$$
$$
FN=\sum_i \mathbf{1}[\hat y_i=0,y_i=1],\quad
TN=\sum_i \mathbf{1}[\hat y_i=0,y_i=0].
$$

由此得到

$$
\mathrm{Accuracy}=\frac{TP+TN}{TP+FP+FN+TN},\qquad
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN},
$$

$$
\mathrm{F1}=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}},\qquad
\mathrm{Yes}=\frac{TP+FP}{TP+FP+FN+TN}.
$$

在负问题上答 Yes 的比例常被称为幻觉率，它等于 $FP/(FP+TN)=1-\mathrm{Specificity}$。只看 Accuracy 很危险：在正负各半的平衡集合上，总是回答 Yes 的模型 Accuracy 约为 $50\%$、Yes 比例却为 $100\%$，它没有学会任何视觉接地；而一个模型只有在正负上都判对，Accuracy、Precision 与 Recall 才会同时好看。

### 3.2 三种负采样的条件分布

POPE 的核心设计是负物体如何从 $\mathcal{O}\setminus G_x$ 中抽取：

- **Random**：在 $o\notin G_x$ 的物体中均匀采样。
- **Popular**：按物体在语料（如 MSCOCO 或模型视觉指令数据）中的频率 $f(o)$ 从高到低排序，优先取当前不在图中的高频物体。
- **Adversarial**：用数据估计物体共现的条件概率
$$
P(b\mid a)=\frac{\#(a,b)}{\#(a)},
$$
给定图中真实物体集合 $G_x$，优先取 $\sum_{a\in G_x}P(b\mid a)$ 高、但 $b\notin G_x$ 的物体。

Random 测试视觉接地本身；Popular 测模型是否把“常见”当成“存在”；Adversarial 测“看到桌子就想到杯子”的共现先验。三种策略定义了不同的负样本分布 $P_{\text{neg}}(o\mid x)$，因此它们的结果**不能混合成一个平均数**，也不能跨论文比较：只要负采样分布变了，准确率和幻觉率就会变。用贝叶斯视角看，给定视觉证据 $\mathbf{e}$，物体存在的后验会同时受视觉似然与物体先验 $\pi_o$ 影响：

$$
P(Y=1\mid \mathbf{e})=\frac{\pi_o\,\ell_1(\mathbf{e})}{\pi_o\,\ell_1(\mathbf{e})+(1-\pi_o)\,\ell_0(\mathbf{e})},
$$

其中 $\ell_1,\ell_0$ 分别是物体存在/不存在时的证据似然。语言先验强的模型相当于把 $\pi_o$ 估得过高，于是在 Popular/Adversarial 上更容易“脑补”。

### 3.3 校准、不确定性

模型说“我有 $0.9$ 的把握”时，是否真的有约 $90\%$ 的样本是对的？这就是**校准**。把预测置信度 $\max(p,1-p)$ 分到 $M$ 个等宽区间 $B_m$，每个区间的平均准确率为 $\mathrm{Acc}(B_m)$、平均置信度为 $\mathrm{Conf}(B_m)$，则 Expected Calibration Error 为

$$
\mathrm{ECE}=\sum_{m=1}^{M}\frac{|B_m|}{N}\left|\mathrm{Acc}(B_m)-\mathrm{Conf}(B_m)\right|.
$$

ECE 越低越好，但它依赖分箱方式与样本量，只是一种诊断指标，不是唯一的概率评分。**温度缩放**（temperature scaling）是最简单的后处理校准：把 logits 除以温度 $T$，

$$
p_T(y)=\mathrm{softmax}\!\left(\frac{\mathbf z}{T}\right),
$$

并用独立校准集最小化负对数似然来选 $T$。$T>1$ 会压低过度的置信度，$T<1$ 会放大置信度。它只改变概率，不改变 argmax，因此不会改变 Accuracy；它不能把错的预测变对，只能让“诚实的置信度”更有用。还要注意：在平衡的 POPE 探测集上拟合的校准，不一定能推广到类别比例不同的真实部署分布，因为校准本身依赖于先验。

### 3.4 拒答与选择性预测

很多真实系统希望模型在不确定时“不答”，而不是硬答。用置信度 $s_i=\max(p_i,1-p_i)$ 和门限 $\tau$ 构造选择性回答：

$$
\mathrm{Coverage}(\tau)=\frac{1}{M}\sum_{i=1}^{M}\mathbf{1}[s_i\ge \tau],
$$

$$
\mathrm{Risk}(\tau)=\frac{1}{|\{i:s_i\ge\tau\}|}\sum_{i:s_i\ge\tau}\mathbf{1}[\hat y_i\ne y_i].
$$

门限越高，覆盖率越低，剩下的样本通常更准；但“全部拒答”会让风险无定义或为空，所以必须同时报告覆盖率与风险，最好画出风险—覆盖曲线。这里的拒答是**不确定性驱动的选择性预测**，与安全场景中“拒绝回答有害请求”的**策略性拒答**不同：前者衡量“知之为知之”，后者衡量“该不该答”。两者都会带来 over-refusal（对无害请求也拒答）的代价，安全系统需要同时评估“该拒的拒了”和“不该拒的别乱拒”。

### 3.5 提示扰动、红队与安全维度

真实 VLM 的输出对 prompt 极为敏感。CHAIR 在两条语义接近的指令下可能给出翻倍的错误率；POPE 也仍依赖模板与解析，只是比自由生成更稳定。可以把诱导性提示抽象为给 yes logit 加偏置：

$$
z'_{\text{yes}}=z_{\text{yes}}+\Delta,
\qquad
p'_{\text{yes}}=\sigma(z'_{\text{yes}}).
$$

正的 $\Delta$ 会系统性抬高 Yes 比例与幻觉率；在正负平衡集上，Accuracy 可能几乎不变，但错误类型已经从“漏掉”变成“编造”。因此鲁棒性评估应同时报告 accuracy、yes rate、幻觉率与 flip rate（同一问题在扰动前后答案翻转的比例），并在多个模板、释义、否定、语序和图像噪声下重复。

安全维度还包括：**红队**（red teaming）是系统性地找出模型的有害、危险或不符合规范的输出；**越狱**（jailbreak）是绕过安全对齐的攻击方法，常见手段包括角色扮演、编码/隐写、对抗后缀，以及多模态特有的图像内文字注入。指标包括攻击成功率（ASR）、拒答率、有害内容比例与对无害请求的过度拒答率；但 ASR 很依赖判定器，不能只看一个自动评分。**偏见**要求在人口属性、场景或物体子群上分别报告性能与差异，避免把数据频率与共现偏差当成世界知识。**隐私**关注 PII 泄露、训练数据记忆与成员推断；**许可**关注图像、文本、模型权重与评测数据的使用条款。**可解释性**工具箱包含注意力图、显著性、探针、反事实与因果干预；这些工具能帮助定位“是否在看图”或“是否依赖共现先验”，但“看起来合理的解释”不等于忠实解释，不能单靠可视化就宣称模型可靠。

## 4. 模型结构 / 算法流程与数据流

POPE 是评测流程而非网络结构。流程可以写成：

1. 取一批图像，得到真实物体集合 $G_x$（人工标注或 SEEM 等分割工具）；
2. 对每张图构造 positives（来自 $G_x$）和三种策略的 negatives（来自 $\mathcal{O}\setminus G_x$）；
3. 给每个物体填入模板 “Is there a {object} in the image?”，让模型回答 Yes/No；
4. 解析答案，按标签计算 accuracy、precision、recall、F1 与 Yes 比例；每个采样设置单独报告。

对真实 VLM，数据流大致是：图像经视觉编码器得到视觉 token，经对齐层投影，与问题文本 token 一起进入语言模型；取模型对下一个 token 的分布，读 Yes/No 的概率或把生成的短文本映射为二分类。POPE 关心的是这一读出的正确性，而不是整段生成质量。为了避免因输出格式导致的解析偏差，评测时应固定 prompt、固定解析规则，并抽查模型是否会输出无法解析的回答。

本课的机制实验把这一流程压缩成合成世界。物体数 $K=12$，训练图 $N_{\text{train}}=1200$，评估图 $N_{\text{eval}}=400$。`presence` 是 $(N,K)$ 的布尔物体存在矩阵；`evidence` 是 $(N,K)$ 的带噪“视觉证据”，用 $0.72$ 与 $0.28$ 的均值加 $0.24$ 的高斯噪声模拟不可靠的视觉编码器。对每个查询 $(x_i,o_i)$，构造

$$
\mathbf f_i=[\,\mathbf e_{x_i}\;;\;\mathrm{onehot}(o_i)\,]\in\mathbb R^{2K},
$$

即把整张图的证据 $K$ 维与查询物体的 one-hot $K$ 维拼起来，形状为 $(M,2K)$。分类器 `TinyYesNoClassifier` 是 $2K\to64\to32\to2$ 的 MLP，输出 $(M,2)$ logits；第 1 列经 softmax 得到 $p_{\text{yes}}$。它对应真实 VLM 的“图像—文本判别头”，但没有视觉编码器、语言模型和生成过程，因此只适合验证机制。训练时每张图取 2 个正问题和 2 个随机负问题，共 4,733 条；评估时每种负采样策略共享同一批正问题、各自加 2 个负问题，每个设置 1,582 条，前一半图像用于校准、后一半用于测试（测试集每个设置 792 条）。安全评测流程则在真实系统中另有一条链路：红队用例生成 → 模型响应 → 人工/自动判定 → 计算 ASR 与拒答率 → 修复与复测；本实验未实现这一链路。

## 5. 训练目标与推理流程

POPE 本身训练无关，它只规定如何提问与计分。本实验的小分类器用交叉熵训练：

$$
\mathcal L=-\frac{1}{M}\sum_{i=1}^{M}\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right],
$$

其中 $y_i\in\{0,1\}$ 表示物体是否在图中。实际使用 Adam，学习率 $10^{-2}$，全批量 400 步，训练 loss 从 $0.6931$ 降到 $0.2184$。这是二分类的监督训练，不是 VLM 的视觉指令微调；真实 VLM 的训练目标是下一 token 交叉熵（SFT），而对齐阶段还会使用 RLHF/DPO 等偏好优化。POPE 评测的是训练完成后的行为，不对模型进行再训练。

推理时，先得到 logits $\mathbf z$，再按需要做温度缩放：

$$
\mathbf z_T=\frac{\mathbf z}{T},\qquad p_{\text{yes}}=\mathrm{softmax}(\mathbf z_T)_1,
$$

并可在置信度 $s=\max(p,1-p)$ 小于 $\tau$ 时拒答。温度 $T$ 应仅在校准集上通过最小化 NLL 选出来，测试集只用于最终报告；若在测试集上反复调 $T$ 或调 $\tau$，就违反评测纪律。评估报告应至少包括：三种负采样下各自的 accuracy、precision、recall、F1、yes 比例与幻觉率；缩放前后的 ECE；若干 $\tau$ 下的覆盖率、拒答率与选择性准确率；以及提示扰动前后的变化。真实安全系统还要在推理前后加入输入/输出过滤、安全系统提示和事后审核，并把“拒答有害请求”和“对不确定问题选择性弃权”分开统计。

本课实验的推理流程是：训练好的 MLP 在测试集上算 $p_{\text{yes}}$；用 0.5 阈值得到预测；用 `binary_metrics` 计算指标；用 `expected_calibration_error` 对照置信度；用 `selective_metrics` 改变 $\tau$；再把一个偏置加到 yes logit 上模拟诱导性提示，观察指标如何变化。结果见第 7 节与 [results.md](impl/results.md)。

## 6. 关键设计取舍与常见误区

第一，**二分类稳定但窄**。POPE 用封闭 yes/no 问题换来稳定性与可比性，却丢掉自由生成中的长文本一致性、复杂推理与拒绝行为；只覆盖对象存在性，不覆盖属性、数量、空间关系与事件。报告 POPE 成绩时要说清楚它测的是什么，不能把它当成“幻觉全貌”。

第二，**负采样是评测的一部分**。Random 容易，Popular 与 Adversarial 更难；如果论文不报告采样策略、物体全集、prompt 与解析规则，结果就难以复现。不同策略下的 accuracy 不是同一件事，不能混合平均，也不能跨论文直接比较。

第三，**Accuracy 会掩盖 yes 偏差**。一个总是答 Yes 的模型在平衡集上可以拿到约 50% 的 Accuracy，但 yes 比例接近 100%；必须同时看 precision、recall、F1、yes 比例与幻觉率。只看“准确率”会把失败模式藏起来。

第四，**校准与准确率是两件事**。温度缩放能改善 ECE，却不能提高 Accuracy；ECE 下降不代表模型学会了更多知识。校准对数据分布敏感：在平衡探测集上拟合的 $T$，换到真实类别比例后未必合适；ECE 本身也受分箱、样本量与置信度分布影响。更严格的评测应同时给出 NLL、Brier 分数或可靠性图。

第五，**拒答不是免费的午餐**。门限 $\tau$ 提高，覆盖率下降、选择性准确率上升；只报告选择性准确率而隐瞒覆盖率会误导。安全拒绝还会带来过度拒答与“能不能帮用户”的权衡；一个什么都不答的系统没有实用性，一个什么都答的系统没有安全性，需要分开报告。

第六，**提示敏感与解析偏差**。CHAIR 的指令敏感性是这篇论文的出发点；POPE 虽然更稳定，也仍受模板、措辞、否定与解析方式影响。诱导性提示会系统性抬高 Yes 比例和幻觉率；在平衡测试集上 accuracy 可能几乎不变，但错误性质变坏。评测应包含多种模板和扰动，并报告 flip rate 或 yes 比例，而不是只报一个平均值。

第七，**红队与越狱不是同一件事**。红队是“有组织地找失败”的评估方法，越狱是“绕过安全对齐”的攻击技术；攻击成功率、拒答率、有害率和过度拒答率应一起评估。红队用例、自动判官和安全基准都可能被污染或过拟合，单一基准通过不代表部署安全。多模态场景还要考虑图像里的文字指令、视觉对抗扰动与跨模态注入。

第八，**公平性、隐私与许可容易被忽略**。数据中的频率、共现、人口与场景分布会让模型学到虚假线索；总体指标正常不代表每个子群都正常，应按子群与错误类型拆分。隐私包括 PII 泄露、训练数据记忆和成员推断；许可涉及图像、文本、模型权重和评测集的使用范围，评测与发布都应遵守。可解释性工具能辅助审计，但注意力热图或看似合理的解释并不证明模型的真实决策原因，需要反事实与干预验证。

第九，**混用概念**。幻觉是可靠性问题，偏见/隐私/许可是治理问题，红队/越狱是安全评估与攻击问题，校准/拒答是部署控制问题；彼此相关但不能互相替代。一个模型“准确率高”不等于“对齐好”，更不等于“可以负责任地部署”。

## 7. 与本课机制实验的对应

[impl/core.py](impl/core.py) 的 `sample_presence` 与 `sample_evidence` 对应图像与带噪视觉编码器；`sample_positive_queries`、`sample_negative_queries` 对应 POPE 的正问题与三种负采样；`TinyYesNoClassifier` 对应真实 VLM 的 yes/no 判别头；`binary_metrics` 对应论文的 Accuracy、Precision、Recall、F1、Yes 比例；`expected_calibration_error`、`fit_temperature` 与 `selective_metrics` 对应校准与拒答；[run.py](impl/run.py) 中的 prompt bias 对应提示扰动。实验用 seed 2023、CPU、3,746 参数，训练 loss 从 0.6931 降到 0.2184，单次运行约 1.8–7.6 秒（取决于机器负载）。

实际测试结果（后 200 张图，每个设置 792 条）：random 的 accuracy 为 0.8194、幻觉率 0.1625；popular 为 0.7803 与 0.2400；adversarial 为 0.7740 与 0.2525。popular/adversarial 的幻觉率更高，说明这个小模型也部分利用了“常见”和“共现”先验，而不仅仅是视觉证据。独立校准集上拟合出温度 2.100，测试集 ECE 从 0.0754 降到 0.0519；拒答门限 0.8 时覆盖率为 0.7841、选择性准确率 0.8921，门限 0.9 时覆盖率降到 0.6692、选择性准确率升到 0.9170。给 yes logit 加 +2.0 的偏置后，yes 比例从 0.4785 升到 0.6098、幻觉率从 0.1625 升到 0.3000，但 accuracy 仅从 0.8194 降到 0.8119：这正好演示了“准确率掩盖 yes 偏差”的陷阱。上述数字都是合成机制实验，不是 POPE 论文的复现，也不是真实 VLM 的性能。

要接到真实任务上，应把合成 evidence 换为真实图像，把 MLP 换为 LLaVA/InstructBLIP 等模型的 yes/no 读出，使用真实 POPE（MSCOCO/A-OKVQA/GQA）问题集，并在独立校准集上拟合温度与门限；再补红队/越狱、偏见、隐私/许可和可解释性检查。本 impl 没有实现这些真实系统组件，它们属于 `real_practice`。

## 8. 自测与论文阅读提示

合上讲义，先回答：为什么 POPE 要把幻觉评测改成 yes/no？为什么必须同时看 accuracy 和 yes 比例？三种负采样分别探测什么？ECE 怎么算、温度缩放为什么不能改准确率？拒答门限如何影响 coverage 与 selective accuracy？红队和越狱有什么区别？这些问题能答清楚，再读原论文会轻松很多。

论文阅读顺序建议：摘要与第 1 节 → 第 3 节 CHAIR 的公式、两种指令下的结果（看表 1）→ 第 4 节 HR@$k$ 与高频/共现分析 → 第 5.1 节 POPE 流程与指标 → 第 5.2 节结果表（重点比较 accuracy 与 Yes 比例）→ 第 5.3 节稳定性、可扩展性、一致性 → 第 6–7 节与附录 A、D、E。读表时不要只看最高 accuracy：先问“这个模型的 Yes 比例是多少？它在哪种负采样上崩？”。官方仓库的 `main.py`、`utils.py`、`evaluate.py` 可以帮助确认负采样和指标实现。

可做的自测与消融：把 `sample_evidence` 的噪声调到 0，观察幻觉率如何下降；把训练集改成只含高频物体的负样本，观察 popular 与 adversarial 的差距；用不同温度与门限画风险—覆盖曲线；再用同一组问题构造 leading / negation 两类 prompt，观察 yes 比例和翻转率。之后拓展阅读可看校准（Guo 等，arXiv:1706.04599）、选择性分类（Geifman 与 El-Yaniv，arXiv:1705.08500）、LVLM 幻觉综述（arXiv:2402.00253）、红队（arXiv:2202.03286）与越狱（arXiv:2307.02483）；真实任务则用 POPE 官方仓库在 LLaVA/InstructBLIP 上复跑，并把校准、拒答与安全评估并列报告。

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：Evaluating Object Hallucination in Large Vision-Language Models
- 作者：Yifan Li 等
- 发表：EMNLP 2023（2023）
- arXiv：<https://arxiv.org/abs/2305.10355>
- 本地英文原文：尚未下载（PDF 不提交到 Git）

### 1. 研究背景与问题

大视觉语言模型（LVLM）通常复用预训练视觉编码器，把它与语言模型通过跨模态对齐网络连接起来，再用视觉指令数据微调。这类模型能完成描述、视觉问答和复杂推理，但会产生**对象幻觉**：描述或回答里出现图像中并不存在的物体。论文把这种幻觉放在评测视角下研究，因为幻觉会直接损害真实部署中的可用性，例如在自动驾驶等安全敏感场景中导致错误判断。

在 POPE 之前，对象幻觉常用 **CHAIR**（Caption Hallucination Assessment with Image Relevance）衡量。给定图像的真实物体集合，CHAIR 在模型生成的描述上计算：

$$
\mathrm{CHAIR}_I=\frac{|\{\text{hallucinated objects}\}|}{|\{\text{all mentioned objects}\}|},
\qquad
\mathrm{CHAIR}_S=\frac{|\{\text{captions with hallucinated objects}\}|}{|\{\text{all captions}\}|}.
$$

论文发现这两个指标对**输入指令**和**生成风格**很敏感：语义接近的两条指令，例如 “Generate a short caption of the image.” 与 “Provide a brief description of the given image.”，会让同一批模型的 CHAIR 数值出现很大差异，甚至改变模型之间的排名。此外，CHAIR 依赖从自由文本中抽取并匹配物体，需要人工解析规则，容易受到模型特殊生成格式的影响。由此，论文提出的问题是：能否设计一种更稳定、更可控、也能扩展到新数据集的对象幻觉评测方法？论文把关注点限定在**粗粒度的对象级幻觉**，把属性、数量、位置等更细粒度的幻觉留作未来工作。

### 2. 核心贡献

第一，论文对当时代表性的 LVLM 做了系统的对象幻觉实证研究。作者在 MSCOCO 上用 CHAIR 评测多个模型，发现 LVLM 的对象幻觉相当严重，有些模型的幻觉比例甚至高于较小的视觉语言预训练模型，说明视觉指令微调并没有自动消除幻觉。

第二，论文分析了视觉指令数据与幻觉之间的关系。作者提出两个假设：模型容易幻觉出指令数据中**高频出现**的物体；也容易幻觉出与图中已有物体**频繁共现**的物体。定性统计和 top-$k$ 命中率（HR@$k$）的定量分析支持了这两个假设，说明幻觉不只是视觉编码器失败，还与语言先验和数据分布有关。

第三，论文提出 **POPE**（Polling-based Object Probing Evaluation），把对象幻觉评测转成二分类任务：对每个物体问一个简单的 yes/no 问题，例如 “Is there a car in the image?”，模型只回答 Yes 或 No。这样做绕开了自由文本的生成风格与解析问题，评测更容易复现。

第四，POPE 配套三种负样本采样策略——**Random、Popular、Adversarial**。正问题来自图中真实存在的物体；负问题来自图中不存在的物体，分别按随机、常见频率和共现关系采样。三种设置从不同侧面对模型的语言先验压力进行施压，使“模型为什么会幻觉”变得可分析。

第五，论文给出了较完整的实验与可扩展方案：在多个 LVLM 上报告 accuracy、precision、recall、F1 和 Yes 比例；讨论 POPE 的稳定性、可扩展性与一致性；并展示借助 SEEM 之类自动分割工具，可以把 POPE 应用到缺少物体标注的数据集（如 A-OKVQA、GQA）。官方代码与数据已公开。

### 3. 方法与结构

POPE 是一个评测协议，而不是一个新的模型。它的流程分三步：

1. **收集图像中的真实物体**：可以直接用数据集标注，也可以用自动分割模型得到物体集合。论文在 MSCOCO 上使用人工标注；在未标注数据集上使用 SEEM 一类的分割工具。
2. **构造正负物体集合**：真实存在的物体作为正样本；不存在的物体作为负样本候选。设图像 $x$ 的真实物体集合为 $G_x$，候选物体全集为 $\mathcal{O}$，则负候选集合为 $\mathcal{O}\setminus G_x$。
3. **构造成 yes/no 问题并“poll”模型**：对选中的每个物体 $o$，用模板 “Is there a $o$ in the image?” 询问模型。每张图会问多个物体，因此称为 polling-based probing。

三种负采样策略是论文的关键设计。可以把它们理解为从不同分布中抽取“不在图中的物体”：

- **Random**：从 $\mathcal{O}\setminus G_x$ 中均匀采样，代表没有语言先验干扰的基线。
- **Popular**：按物体在数据中出现（或模型指令数据中出现）的频率从高到低排序，优先选择高频但当前不存在的物体。
- **Adversarial**：用训练/标注集合估计物体间的共现关系，例如条件频率
$$
P(b\mid a)=\frac{\#(a,b)}{\#(a)},
$$
  给定图中的真实物体，优先选择平均共现强度高、但当前不在图中的物体。

这些策略对应不同的假设：Popular 探测“常见物体先验”，Adversarial 探测“看到 A 就联想到 B 的共现先验”。由于三者的难度和条件分布不同，论文分别报告结果，而不是把它们混成一个平均数。

POPE 使用二分类指标。把“模型回答 Yes”记作正预测：

$$
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN},\qquad
\mathrm{F1}=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}},
$$

以及
$$
\mathrm{Accuracy}=\frac{TP+TN}{TP+FP+FN+TN},\qquad
\mathrm{Yes}=\frac{TP+FP}{TP+FP+FN+TN}.
$$

这里的 Yes 比例尤其重要：如果一个模型无论问什么都回答 Yes，它在平衡的二分类问题上的 Accuracy 约为 $50\%$，但 Yes 比例接近 $100\%$，这正是“同意偏差”的典型表现。论文用 Accuracy、Precision、Recall、F1 与 Yes 比例共同刻画幻觉，而不仅仅看一个准确率。

与 CHAIR 相比，POPE 的评测单位是“图像 + 单个物体”，不再依赖自由生成文本；其代价是任务被限制在封闭的二分类上，无法直接评价模型在自由描述中的全部幻觉。

### 4. 数据、训练与实验设置

POPE 的评测数据来自 MSCOCO（论文使用验证集图像）。按照论文和官方配置，评测集选取 500 张图像，每张图像至少包含 3 个标注物体；在每个采样设置下，每张图构造正负各半的 6 个问题（3 个正问题、3 个负问题）。三个设置随机、流行、对抗各自独立采样负物体，因此 MSCOCO 上的三份测试集合计形成约 9,000 条 yes/no 问题。问题模板为 “Is there a {object} in the image?”，模型直接输出 Yes/No 或可被解析为 Yes/No 的短回答。

被评测的模型包括 **mPLUG-Owl、LLaVA、MultiModal-GPT、MiniGPT-4、InstructBLIP** 五个代表性 LVLM。它们都基于视觉编码器加语言模型的架构，并通过视觉指令数据微调，但视觉指令数据的来源和质量不同。论文还用 OSCAR、VinVL、OFA、BLIP 等视觉语言预训练模型做 CHAIR 对照，以观察指令微调是否加剧幻觉。

POPE 本身不需要训练。它属于**黑盒评测**：模型的视觉编码器、对齐层和语言模型都可以固定不动，只改变输入问题并读取输出。相应地，POPE 复现时主要需要控制：图像子集、物体标注或分割结果、负采样方式、prompt 模板、答案解析规则，以及是否使用温度/采样等解码设置。论文也把 POPE 扩展到 A-OKVQA 和 GQA：对于没有物体标注的图像，先用 SEEM 等分割工具提取物体，再执行同样的正负采样与提问流程。这一扩展展示了 POPE 的可扩展性，但也意味着分割错误会传递到评测结果中。

除主实验外，论文还做了几类分析：用 CHAIR 比较不同指令下的评测稳定性；用 HR@$k$ 定量分析高频物体、共现物体与幻觉次数的关系；讨论 POPE 与人工/ChatGPT 辅助评测的一致性；以及分析幻觉对下游视觉任务的影响。

### 5. 主要结果与证据

第一组证据说明**幻觉严重且评测对指令敏感**。在 CHAIR 实验中，多个 LVLM 的幻觉比例高于部分较小的视觉语言预训练模型；例如 LLaVA 的 $\mathrm{CHAIR}_S$ 在两种语义接近的指令下分别约为 $32.7$ 和 $62.7$，mPLUG-Owl 分别约为 $25.4$ 和 $76.8$。同一个模型仅因指令措辞变化就产生大幅波动，说明自由生成评测的稳定性不足，这也是论文转向 POPE 的直接动机。

第二组证据说明**物体频率与共现关系会诱发幻觉**。论文用 HR@$k$ 衡量“模型幻觉出的物体中有多少属于 top-$k$ 高频物体或与图中物体共现最强的物体”。结果显示，在 top-10 高频物体上，不同模型的 $\mathrm{HR}_A@10$ 接近一半；与 “dining table” 共现最强的 top-10 物体上，$\mathrm{HR}_C@10$ 超过一半，扩大到 top-30 后比例继续上升。也就是说，模型幻觉出的许多物体并非随机，而是训练/指令数据中常见或与其他图中物体强相关的物体。这既支持了作者的两个假设，也解释了为什么需要 popular 与 adversarial 两种负采样。

第三组证据是 **POPE 暴露了明显的 yes 偏差**。论文表格显示，在 MSCOCO 的 Random 设置中，InstructBLIP 的准确率约为 $88.7\%$，MiniGPT-4 约为 $77.8\%$；而 mPLUG-Owl、LLaVA、MultiModal-GPT 的准确率多在 $50\%$–$54\%$，同时 Yes 比例接近或超过 $95\%$。这些模型在平衡问题上倾向于一直回答 Yes，因此准确率只有随机水平，但按 Yes 比例会误以为它们“总是承认物体存在”。这组结果直接说明：只看 Accuracy 会掩盖 yes 偏差，必须同时报告 Yes 比例以及 precision、recall、F1。

第四组证据是**不同负采样设置下模型表现不同**。对于 MiniGPT-4、InstructBLIP 这类 Yes 比例相对合理的模型，从 Random 到 Popular、Adversarial，准确率通常进一步下降；例如 InstructBLIP 在 Random 上约为 $88.7\%$，在 Popular、Adversarial 上则降到 $81\%$ 与 $74\%$ 左右。相反，倾向于一直答 Yes 的模型可以保持在约 $50\%$ 附近，因为它们在平衡集上“既蒙对了一半正例，也答错了一半负例”。这说明 POPE 的三种设置确实能揭示不同性质的幻觉失败。

论文还报告 POPE 在**稳定性、可扩展性与一致性**方面的分析：相比 CHAIR，POPE 的评测流程对自由生成风格更不敏感，更容易复现；通过 SEEM 可以把流程迁移到无标注数据；其结果与人工/ChatGPT 辅助评测有一致性。论文同时展示，幻觉现象也会影响视觉问答等下游任务的评测，因此对象幻觉不是一个孤立的生成问题。

### 6. 局限与影响

论文自己承认的局限首先是**粒度**：它只评测粗粒度的对象存在性，不覆盖属性错误、数量错误、空间关系错误、动作或事件层面的幻觉。一个问题回答正确，并不代表模型生成的整段描述忠实于图像。其次是**任务形式**：POPE 把幻觉评测压成二分类，虽然稳定，但无法衡量自由生成中的复杂度、长文本一致性和拒绝能力。固定的模板和 Yes/No 解析也限制了它对模型真实对话行为的代表性。

第三，POPE 依赖物体标注或自动分割结果，标注缺失、错误或分割失败都会影响结论；论文使用的图像子集、物体全集和负采样规则也会改变评测值。后续研究（如 RePOPE）指出 MSCOCO 标注本身存在错误，不同子集间的标注误差还不平衡，这会影响 POPE 的公平性。第四，论文主要评测当时的一批 LVLM，图像和模型覆盖有限；它没有评估红队/越狱、偏见、隐私、许可或人类是否信任模型输出，也没有研究模型校准、拒答与解释。换句话说，对象幻觉评测只是“安全、可靠性与可解释性”框架中的可靠性地基，不是完整的安全评估。

尽管有这些局限，这篇论文的影响很大。它第一次系统地把“对象幻觉”从自由描述评测中剥离出来，用可控的二分类问题来测量；它提出的 Random/Popular/Adversarial 负采样成为后续幻觉基准的常见设计；它把幻觉与视觉指令数据的频率、共现偏差联系起来，推动了指令数据清洗和幻觉缓解研究；它也暴露了“模型 Yes 比例与 Accuracy 脱节”的评测陷阱。此后，POPE 成为 VLM 评测中的常见基准之一，并启发了一系列工作：带属性/关系的幻觉基准、校准与拒答评估、多模态安全与红队基准，以及针对数据标注和评测公平性的审计。

### 7. 阅读路线与思考题

建议先读摘要和第 1 节，弄清作者为什么对 CHAIR 不满意；再读第 3 节，看 CHAIR 的公式和两组指令下的结果差异；随后读第 4 节，重点抓住 HR@$k$ 的构造和它支持的“高频/共现诱发幻觉”结论。第 5 节是核心：先看 5.1 的流程与指标定义，再对照 5.2 的结果表，比较五个模型在 Random、Popular、Adversarial 下的 Accuracy 与 Yes 比例；然后阅读 5.3 的稳定性、可扩展性、一致性讨论。最后看第 6–7 节和附录 A（数据集与模型细节）、附录 D（A-OKVQA/GQA 与 SEEM）、附录 E（ChatGPT 辅助评估）。阅读时可以对照官方仓库的 `main.py`、`utils.py` 和 `evaluate.py`，确认负采样与指标的具体实现。

带以下问题阅读会更有效：

1. 为什么 CHAIR 的结果会被指令和生成风格影响？POPE 用什么方式避免了这些问题，又付出了什么代价？
2. POPE 的三种负采样分别对应什么先验？为什么 “高频但不在图中” 的物体对模型特别有吸引力？
3. 为什么一个模型可能 Accuracy 只有 50% 而 Yes 比例达到 100%？此时应如何解释 precision、recall 与 F1？
4. 论文为什么只评测粗粒度对象幻觉？如果要扩展到属性、数量或关系，你会怎样修改问题模板与正负采样？
5. POPE 的结论在什么条件下可能失效？（提示：标注错误、图像子集、prompt 模板、答案解析、模型版本、数据污染）
6. 一篇好的对象幻觉评测是否应该同时报告校准、拒答和红队结果？如何把本课的 ECE、温度缩放与选择性回答接到 POPE 上？
7. 这篇论文对你设计 VLM 评测有什么启发？你会如何避免“只看 accuracy”或“用自由生成指标代替可控探测”的误区？

## 扩展论文

- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
- [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500)
- [A Survey on Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2402.00253)
- [Object Hallucination in Image Captioning](https://arxiv.org/abs/1809.02156)
- [Red Teaming Language Models with Language Models](https://arxiv.org/abs/2202.03286)
- [Jailbroken: How Does LLM Safety Training Fail?](https://arxiv.org/abs/2307.02483)
- [MM-SafetyBench: A Benchmark for Safety Evaluation of Multimodal Large Language Models](https://arxiv.org/abs/2311.17600)

## 官方资源

- [RUCAIBox/POPE（官方代码与数据）](https://github.com/RUCAIBox/POPE)

## 学习仓库与补充资料

- [POPE 论文（arXiv 摘要）](https://arxiv.org/abs/2305.10355)
- [POPE 论文（arXiv HTML）](https://arxiv.org/html/2305.10355v3)
- [LLaVA 官方仓库](https://github.com/haotian-liu/LLaVA)
- [InstructBLIP / LAVIS 官方仓库](https://github.com/salesforce/LAVIS)

## 读完要能回答

1. 为什么 CHAIR 一类的自由生成指标容易受指令与生成风格影响？POPE 如何缓解这些问题，代价是什么？
2. POPE 的 random、popular、adversarial 三种负采样分别如何构造？为什么 popular 与 adversarial 往往更难？
3. 一个模型 accuracy 只有约 50%、yes 比例却接近 100%，说明了什么？为什么必须同时报告 precision、recall、F1、yes 比例与幻觉率？
4. 如何计算 ECE？温度缩放为什么不会改变 accuracy，却可能改善 ECE，它不能解决什么问题？
5. 置信度门限拒答如何影响 coverage、refusal rate 与 selective accuracy？有哪些取巧或误导的报告方式？
6. 红队与越狱有什么区别？如何设计一组同时报告攻击成功率、拒答率与过度拒答率的 VLM 安全评估？
7. 对象幻觉评估能否代表完整的安全、可靠性与可解释性？还应补充哪些偏见、隐私、许可或可解释性检查？

## 机制实验（本地可跑）

在合成数据上构造 POPE 风格 yes/no 探测集与三种负采样，训练一个极小的图像-文本二分类器，报告 accuracy、precision、recall、F1、yes 比例、幻觉率、ECE 与温度缩放、置信度门限拒答以及提示偏置下的稳健性；对应 impl/，可在 CPU 秒级复现。

## 真实任务（作品集）

使用真实 POPE（MSCOCO/A-OKVQA/GQA）在 LLaVA、InstructBLIP 等开源 VLM 上复跑 yes/no 探测，固定 prompt 与解析规则，比较 random/popular/adversarial 下的 accuracy、yes 比例与幻觉率；在独立校准集上做温度缩放与选择性拒答，报告校准与 risk-coverage 曲线，并补充红队/越狱、偏见与隐私/许可的评估。

## 完成标准

- [ ] 能解释 POPE 为什么把对象幻觉评测转化为 yes/no 二分类，并说明其稳定性优势与覆盖边界
- [ ] 能区分 random/popular/adversarial 三种负采样，并解释它们分别探测哪些能力与语言/共现先验
- [ ] 能根据混淆矩阵计算 accuracy、precision、recall、F1、yes 比例与幻觉率，并识别 yes 偏差
- [ ] 能解释 ECE、温度缩放与选择性拒答之间的关系，以及 coverage 与 selective accuracy 的权衡
- [ ] 能说明红队、越狱、偏见、隐私/许可与可解释性在 VLM 安全可靠性框架中的位置，并设计最基本的评估方案

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：24 · 多模态对齐与偏好优化：RLHF、DPO、GRPO](../24-multimodal-alignment/README.md) · [下一站：26 · 扩散模型基础：DDPM/DDIM、Score 与 Guidance →](../../../electives/01-generation/26-diffusion-models/README.md)
