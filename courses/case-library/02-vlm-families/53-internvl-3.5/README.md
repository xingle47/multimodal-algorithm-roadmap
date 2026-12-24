# 53 · InternVL 3.5

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency**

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
- [原始论文详解](paper/README.md)

## 为什么读它

InternVL3.5 更强调通用性、推理和推理效率，适合看开源 VLM 如何向可部署的推理模型演进。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency
- 作者：Weiyun Wang, Zhangwei Gao 等（InternVL Team）
- 发表：arXiv preprint / 技术报告（2025）
- arXiv：<https://arxiv.org/abs/2508.18265>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

到 2025 年，开源多模态模型的感知能力已大幅接近闭源模型，但复杂推理（数学、科学、图表、文档、GUI 操作）和部署效率仍是瓶颈。强化学习是提升 LLM 推理的常见手段，但直接用于多模态模型有两个难点：离线偏好优化只用固定偏好数据，收敛稳定但可能受分布限制；在线策略优化能从采样和可验证奖励中探索，却需要大量 rollout、训练不稳定且成本高。另一方面，高分辨率视觉 token 的 LLM 计算开销很大，而视觉编码器与语言模型的计算特征不同，直接串行部署在单卡或同一设备上会造成负载不均。InternVL 3.5 因此要回答：能否把离线与在线 RL 组合成一个稳定且能继续探索的推理提升框架？能否在不牺牲性能的前提下动态削减视觉 token，并让视觉编码器与 LLM 的部署解耦以提升吞吐？同时，3.5 还希望把能力扩展到 GUI 交互与具身智能体。

### 2. 核心贡献

第一，提出级联式强化学习（Cascade RL）：先用离线 RL 在偏好数据上稳定收敛，再用在线 RL 在采样与验证反馈中做细化对齐，形成由粗到细的两阶段训练。第二，提出视觉分辨率路由（ViR）：按视觉语义动态调整视觉 token 的分辨率与数量，在尽量保持性能的同时减少视觉序列长度；配合它的模型系列称为 InternVL3.5-Flash。第三，提出解耦视觉-语言部署（DvD）：把视觉编码器与语言模型放在不同 GPU 上，让二者并行流水线执行，平衡计算负载与显存。第四，发布从 1B 到 241B 的 9 种尺寸模型，包括 241B 总参数、28B 激活的 MoE 模型 InternVL3.5-241B-A28B；论文报告相对 InternVL3 最高 16.0% 的整体推理提升和 4.05 倍的推理加速，并把这些收益归因于 Cascade RL、ViR 与 DvD 的组合。第五，扩展 GUI 交互与具身智能体能力；最大的 241B-A28B 在开源多模态、推理、文本与智能体任务上报告当时最优，缩小与 GPT-5 等闭源模型的差距。

### 3. 方法与结构

InternVL3.5 延续 ViT-MLP-LLM 的骨架与动态高分辨率、可变形视觉 token 的管线：图像按 $448 \times 448$ 切块，InternViT 编码后经 Pixel Unshuffle 与 MLP 投影，送入 LLM；多图/视频按帧组织。Cascade RL 的第一阶段是离线 RL：给定偏好对 $(y_w, y_l)$，用类似 MPO 的组合目标 $\mathcal{L}_{\text{off}} = \mathcal{L}_{\text{pref}} + \mathcal{L}_{\text{quality}} + \mathcal{L}_{\text{gen}}$ 优化策略，使其学习 chosen 回答的相对偏好、绝对质量和生成方式，从而在固定数据上稳定收敛并固定输出风格。第二阶段是策略从离线策略 $\pi_{\text{off}}$ 出发，在线采样与优化：对每个输入采样 $G$ 个回答，得到标量奖励 $r_i$，在组内归一化优势

$$ A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}, $$

再做策略梯度更新

$$ \mathcal{L}_{\text{on}} = -\mathbb{E}_{x}\left[\frac{1}{G}\sum_{i=1}^{G} A_i \log \pi_\theta(y_i\mid x)\right]. $$

组内归一化提供组内 baseline，降低方差并让更新方向表达“比同组平均更好”或“更差”。奖励可来自可验证的规则、答案匹配或奖励模型。论文的对比实验显示，这种先离线、后在线的方式在同样甚至更少算力下比直接在线的 GSPO 取得更大的推理提升，并给出一组 GPU 时数的对照。

ViR 是一个轻量路由模块，根据视觉区域的语义信息量决定 token 走“高分辨率路径”（保留更多 token，适合文字、图表、密集细节）还是“低分辨率路径”（保留更少 token，适合背景或简单区域）。因此，不同图像甚至不同区域进入 LLM 的视觉 token 数可以不同；它的目标是动态减少序列长度，同时让信息密集区域继续获得足够分辨率；搭配 ViR 的版本即 InternVL3.5-Flash。DvD 则处理部署侧：把视觉编码器放在一颗 GPU、语言模型放在另一颗 GPU，视觉编码器把压缩后的视觉 token 传给 LLM；当前请求的 LLM prefill/decode 可以与下一批图像的视觉编码重叠，形成流水线。DvD 减少单卡显存压力并让异构计算负载更均衡，代价是需要多卡互联与额外的 token 传输/调度，它主要面向多 GPU 服务场景。

### 4. 数据、训练与实验设置

预训练与 SFT 延续 InternVL3 的管线，模型在 InternVL3 的基础上做后训练扩展；为新增的 GUI 交互与具身任务补充了相应数据和 SFT。Cascade RL 的离线阶段使用偏好数据做 MPO 类训练，在线阶段使用可验证奖励或奖励模型，在数学、科学、文档/图表、GUI 等任务上采样并更新策略。据论文，较大的 MoE 模型在所有模型中以 241B 总参数和 28B 激活运行；训练还使用了优化的 RL 基础设施，以支持多域数据比例、验证器与在线 rollouts。

评测分为三类：一是推理任务（MMMU、MathVista 等，摘要特别点名这两个基准）；二是通用多模态、纯文本和智能体任务，用来展示综合能力以及新增的 GUI/具身能力；三是效率，测试在不同分辨率下的请求吞吐和加速比，并以 InternVL3 为基线，对 DvD、ViR 以及两者组合分别做消融。RL 算法的对照包括 GSPO 等在线策略优化方法；效率实验覆盖 38B 与 241B-A28B 两个模型以及多种分辨率（论文表格中如 896 分辨率）。模型规模共 9 档，覆盖 1B 到 241B。

### 5. 主要结果与证据

摘要给出的总体结果是：相对 InternVL3，整体推理性能最高提升 16.0%，推理加速最高 4.05 倍；最大的 InternVL3.5-241B-A28B 在开源多模态、推理、文本和智能体任务上达到当时最优，缩小了与 GPT-5 等闭源模型的差距。Cascade RL 的收益集中在推理：论文在 MMMU、MathVista 等基准上报告明显提升；与 GSPO 的对照显示，Cascade RL 用约一半的 GPU 时数取得了更高的推理提升（论文实验部分的对比），说明两阶段设计不仅提升最终分数，也改善单位算力收益。效率方面的证据来自吞吐表：在 896 分辨率下，InternVL3.5-38B 的基线为 2.71 请求/秒，只加 DvD 提升到 5.06（1.87 倍），再加 ViR 提升到 10.97（4.05 倍）；241B-A28B 从 2.54 到 4.73（1.86 倍）再到 8.81（3.47 倍）。这些数字把 ViR 与 DvD 各自贡献分开，说明双卡解耦和路由压缩是叠加的加速来源。对于 ViR，官方对 Flash 版本的介绍称其视觉序列长度可减少约一半，同时保持接近原模型的性能；在 DocVQA、OCRBench 等高分辨率任务上，速度收益更明显。需要说明，这类对比是在特定分辨率、batch、硬件和并行配置下得到的，不能直接外推到所有部署环境。

### 6. 局限与影响

局限方面：第一，Cascade RL 仍以偏好数据和可验证奖励/奖励模型为前提，偏好数据覆盖不足或验证器不准确时，离线阶段可能固化错误偏好，在线阶段可能被奖励漏洞引导；两阶段管线比单阶段更复杂，需要调 curriculum 与训练预算。第二，在线 RL 的采样和奖励评估昂贵，尤其当奖励由大模型或人工规则给出时；论文的算力优势结论（相对 GSPO）是否成立也依赖具体任务和 rollout 配置。第三，ViR 的路由是学习出来的，可能把包含小字、细线或罕见布局的区域误判为“低信息量”而降低分辨率，导致细粒度 OCR/定位退化；路由器的训练数据分布也决定了它的泛化边界。第四，DvD 需要多 GPU 和高带宽互联，对单卡、手机和边缘设备不可用，并且 token 传输与流水线调度可能抵消一部分收益；论文的吞吐提升依赖硬件和分辨率，不能直接作为端到端成本收益。第五，241B-A28B 仍是数据中心规模，其 MoE 部署、显存和通信成本很高；智能体/GUI 任务处在早期，基准验证不等于真实生产可靠性；与 GPT-5 的比较是基于特定基准，评测设置与数据污染仍会影响结论。第六，论文是技术报告，数据与训练细节的公开程度有限，复现成本高。影响方面，InternVL3.5 把“离线偏好 RL 加在线可验证奖励 RL”的级联训练写成可复用的配方，为多模态强化学习提供了比纯离线或纯在线更稳定的折中；ViR 与 DvD 则把效率问题从模型压缩扩展到按需路由和多 GPU 流水线，反映了 2025 年后大模型服务化的方向。其 241B-A28B MoE 与 GUI/具身能力也把开源多模态模型推向智能体应用；后续工作会在路由精度、奖励系统、在线 RL 稳定性与部署成本上继续改进。

### 7. 阅读路线与思考题

建议先读摘要和引言，抓住 Cascade RL、ViR、DvD 与 9 档模型；再读 Cascade RL 的两阶段公式与对照实验，随后读 ViR/DvD 的效率表和消融，最后看 241B-A28B 的综合结果与 GUI/具身案例。思考题：(1) 离线 RL 与在线 RL 各自提供什么信号和风险？级联顺序为什么不能反过来？(2) 组内归一化优势如何降低方差？当同组奖励全相同或方差很小时会发生什么？(3) Cascade RL 与 GSPO 的对照能否把增益归因于“离线预训练”而不是超参数或 rollout 预算？应如何设计更严格的对照？(4) ViR 如何判断哪些区域需要高分辨率？错误路由的代价由谁承担？怎样验证训练/测试分布外图像上的路由？(5) DvD 的流水线在什么负载下收益最大？它对单卡部署和端侧设备意味着什么？(6) 896 分辨率下 38B 的 4.05 倍加速包括哪些阶段？换成 224 或更高分辨率会怎样？(7) 若要复现实用场景中的吞吐结论，需要固定哪些变量？哪些报告的指标（如请求/秒、GPU 时数）可能随硬件改变？

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL3.5-8B）](https://huggingface.co/OpenGVLab/InternVL3_5-8B)

## 学习仓库与补充资料

- [InternVL 官方 README](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. InternVL3.5 在推理能力上做了哪些训练/测试改进？
2. 级联式强化学习（cascaded RL）的训练逻辑是什么？
3. 效率优化体现在模型、数据还是推理部署层？
4. 多图、视频、grounding 任务的支持有什么变化？
5. 相较 InternVL3，部署成本如何变化？

## 机制实验（本地可跑）

在 5090 上跑 InternVL3_5-8B，测试多图、视频和 grounding；记录吞吐、显存和延迟。与 InternVL3-8B 做 50 条对比。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：52 · InternVL3](../52-internvl3/README.md) · [下一站：54 · GLM-4.1V / GLM-4.5V →](../54-glm-4.1v-4.5v/README.md)
