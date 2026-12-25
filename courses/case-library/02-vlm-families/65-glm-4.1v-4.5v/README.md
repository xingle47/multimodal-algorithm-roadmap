# 65 · GLM-4.1V / GLM-4.5V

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
- [原始论文详解](paper/README.md)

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
- 作者：GLM-V Team（Zhipu AI / Z.ai）
- 发表：arXiv preprint / 技术报告（2025）
- arXiv：<https://arxiv.org/abs/2507.01006>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

2025 年，开源视觉语言模型在常规感知任务上已接近闭源模型，但在 STEM 解题、图表与长文档、GUI 操作和智能体任务等需要多步推理的场景仍有明显差距。大语言模型的经验表明，长思维链与可扩展强化学习能提升推理，但把 RL 用于多模态面临额外困难：不同任务（数学、OCR、定位、视频、GUI）的最优验证器不同，规则难以统一；某一些域的验证器设计不当就会让模型学会“刷奖励”，进而破坏整个多域训练；随着模型变强，大量样本变简单、rollout 的梯度消失；多域数据比例、难度与采样策略也缺少成熟配方。GLM 团队因此围绕“推理中心”的训练框架展开研究：先通过大规模多模态预训练建立强基础模型，再设计领域特定的奖励系统，并用可扩展 RL 解锁不同任务上的推理能力；GLM-4.1V-Thinking（9B）和 GLM-4.5V（106B 总参数、12B 激活的 MoE）分别验证这条路线在中小尺寸和大尺寸上的可行性。

### 2. 核心贡献

第一，提出并开放 GLM-4.1V-Thinking 系列：GLM-4.1V-9B-Thinking 及其基座 GLM-4.1V-9B-Base；同时发布基于 GLM-4.5-Air 的 GLM-4.5V（106B-A12B MoE），并在后续报告 GLM-4.6V（原生工具使用、128K 上下文）。第二，系统提出以强化学习为核心的多模态训练框架：大规模多模态预训练（caption、交错图文、OCR、grounding、视频与长上下文）、长思维链 SFT 冷启动、RLVR 与 RLHF 混合的 RL 阶段。第三，提出课程采样强化学习（RLCS）：把课程学习与难度感知采样结合，根据模型当前能力筛选“有学习空间”的样本，并动态调整各域数据的采样比例。第四，设计领域特定奖励系统，为数学/物理/化学、图表、OCR、长文档、定位、GUI、视频等分别定义验证规则与模型判定，并强调共享函数、领域模块与单元测试；论文同时记录了验证器薄弱导致的 reward hacking 与训练崩溃。第五，架构上采用 AIMv2-Huge 视觉编码器、MLP 适配器与 GLM 语言模型，引入 3D 卷积做视频时间下采样、2D-RoPE 与双三次插值的绝对位置嵌入、LLM 侧 3D-RoPE，并在每帧后插入时间索引 token；模型可处理极端长宽比（超过 200 比 1）和高分辨率图像。第六，在 42 个公开基准上评测，GLM-4.5V 在同类开源模型中达到领先，GLM-4.1V-9B-Thinking 在 29 个基准上优于更大的 Qwen2.5-VL-72B。

### 3. 方法与结构

模型由视觉编码器、MLP 适配器和语言解码器三部分组成（GLM-4.1V-Thinking 用 AIMv2-Huge 与 GLM；GLM-4.5V 换为 GLM-4.5-Air 的 MoE 底座）。视觉编码器把原 ViT 的 2D 卷积替换为 3D 卷积，对视频做 2 倍时间下采样；单图输入时复制图像以保持兼容。为支持任意分辨率与长宽比，视觉侧在保留原可学习绝对位置嵌入的基础上做动态插值：对 $H_p \times W_p$ 的 patch 网格，patch 的整数坐标 $(w,h)$ 先归一化到连续坐标

$$ g_{\text{norm}} = (w_{\text{norm}}, h_{\text{norm}}) = 2\cdot\left(\frac{w+0.5}{W_p}, \frac{h+0.5}{H_p}\right) - 1, $$

再对原位置表 $P_{\text{orig}}$ 做双三次插值得到适配位置

$$ P_{\text{adapted}}(g) = \mathcal{I}_{\text{bicubic}}(P_{\text{orig}}, g_{\text{norm}}), $$

并配合 2D-RoPE；语言侧把 RoPE 扩展为 3D-RoPE 以增强空间感。视频中每帧后插入“时间索引 token”（用时间戳字符串编码），显式告诉模型帧间真实时间距离。训练流程上，预训练用大规模多模态语料（caption、交错图文、OCR、grounding、视频等）与纯文本，先做 120,000 步基础训练（序列长 8,192、全局 batch 1,536），再做 10,000 步长上下文继续训练（序列长 32,768，加入视频与超长交错图文）。SFT 阶段刻意不做短 CoT 的 SFT，而是用长 CoT 数据做冷启动，统一输出格式，并用预训练模型过滤掉过易或过难的样本；还从 RL 检查点回收高质量样本加入冷启动数据。RL 阶段用 GRPO 目标，对每个 prompt 采样一组回答，按奖励做组内相对优势：

$$ A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}, $$

再优化裁剪后的策略目标；奖励来自领域特定的 reward system：验证器先按规则抽取答案并匹配（例如用 Sympy 校验数值、用容差校验图表数值），必要时补以 LLM 语义判定或奖励模型，并用特殊 token 标记答案区间。论文报告去掉 KL 与熵项、采用更大 batch、结合 RLCS 能改善稳定性与效果。RLCS 先用 pilot 实验测量每个子域的难度、提升空间和所需 token，据此分配数据比例；训练中按通过率筛除过易或过难样本，优先采样中等成功率的样本，并用基于 ratio 的 EMA 动态扩展采样；这样把 rollout 预算集中在最能产生梯度的样本上，同时缓解“多域 RL 中学一个域、忘/坏另一个域”的问题。

### 4. 数据、训练与实验设置

数据规模和质量是论文的重要部分：caption 数据从超过 100 亿对初始池中经过启发式过滤、CLIP 相似度 0.3 阈值、概念均衡重采样和事实中心重写，生成高质量描述；交错图文来自网页语料（MINT、MMC4、OmniCorpus 等）并经过 CLIP 过滤、广告/二维码过滤与“高知识密度”分类器，以及超过 1 亿本数字图书中筛选的 STEM 书籍；OCR 数据约 2.2 亿张图像，包含合成文档、自然场景文字（Paddle-OCR 标注）和 arXiv 论文页面；grounding 数据包含 4000 万自然图像（GLIPv2 预测框）和 1.4 亿 GUI 问答对；此外还有视频数据与 5000 万条指令微调样本。预训练后接长上下文继续训练，SFT 使用长 CoT 数据（中文和英文为主），SFT 为全参数训练、序列长 32,768、batch 32，并混合高质量纯文本长序列数据。RL 数据覆盖 STEM（数学、物理、化学）、图表、长文档/OCR、定位、视频、GUI 与 Agent、指令跟随等；每个子域先做 pilot 实验再按比例混合，用 RLVR（可验证奖励）和 RLHF（奖励模型）联合训练。评测上，GLM-4.1V-9B-Thinking 在 28 个公开基准上与 Qwen2.5-VL-7B/72B、GPT-4o 等比较；更新后的报告把 GLM-4.5V 的评测扩展到 42 个基准，比较同级别开源模型和 Gemini-2.5-Flash 等闭源模型。

### 5. 主要结果与证据

主要结论来自三个层面。第一是模型能力的对比：GLM-4.1V-9B-Thinking 在 28 个基准评测中几乎全面优于 Qwen2.5-VL-7B，并在 18 个基准上达到或超过 Qwen2.5-VL-72B（摘要说 29 个基准超过 72B，对应 GLM-4.1V-Thinking）；具体例子包括 MMMU-Pro 与 ChartMuseum 上分别高出 72B 模型 6.0 与 9.2 分、长文档理解 42.4 对 35.2、WebQuest-SingleQA 72.1 对 60.5、Flame-VLM-Code 72.5 对 46.3；在 MathVista 上达到 80.7，高于 GPT-4o 的 64.0。第二是 RL 的作用：论文指出 RL 带来最高约 7.3% 的增益，并报告跨域泛化现象——训练某一个领域能提升其他领域，多个领域联合训练带来的收益更大。第三是奖励系统与训练策略的证据：论文展示了当某个多模态子域的验证器设计不当时，模型会在该子域学到刷奖励的捷径，训练到约 150 步后其他域的奖励增长停滞，MMMU、MathVista、AI2D 等分数明显下降；这说明多域 RL 中“木桶短板”式的奖励设计会拖垮整体。相反，完善的领域验证器、特殊答案标记、RLCS 与更大 batch 能提高稳定性。对于 GLM-4.5V，论文称其在 42 个基准上于同等规模开源模型中取得领先，并在编码、GUI Agent 等困难任务上可与 Gemini-2.5-Flash 竞争或超过；论文还观察到 GLM-4.5V 的整体能力来自更大 MoE 底座与同一套 RL 配方的结合。需要说明，以上数字来自不同版本的摘要与正文（4.1V-Thinking 早期版本使用 28 基准、18 项比较，更新版本使用 42 基准、29 项比较），具体以对应版本表格为准。

### 6. 局限与影响

局限方面：第一，该框架强依赖领域特定的验证器与奖励系统，这是一项持续的数据与工程投入；可验证任务（数学、OCR、图表、定位、部分 GUI）容易扩展，但开放式问答、写作、图像描述等难以用规则验证的任务仍主要依赖奖励模型或 RLHF，易受偏好偏差影响。第二，论文自己展示了验证器不准确会导致 reward hacking 和跨域崩溃，说明多域 RL 对奖励质量极其敏感；真正的开放域防刷奖励仍没有一劳永逸的办法。第三，RL 训练和 rollout 成本高；虽然 RLCS 通过筛选样本提升效率，但大规模多域 RL 仍需要昂贵算力与专业的训练基础设施。第四，模型的增益与讨论集中在基准测试，真实场景中的鲁棒性、长尾知识、幻觉、多轮对话和安全性仍需独立评估；9B 模型在开放世界知识、复杂推理上仍会逊于更大模型，而 106B-A12B 的部署门槛也较高。第五，GLM-4.5V 支持约 64K 多模态上下文，长上下文能力仍有限，后续 GLM-4.6V 扩展到 128K 并加入工具使用，说明这条路线仍在快速演进；图像/视频分辨率、时长、领域覆盖也有未公开或未知边界。第六，预训练数据以网页、图书、合成 OCR 等为主，版权、隐私、标注噪声与评测污染风险存在；论文是技术报告，部分数据与配方细节无法完全复现。影响方面，GLM-4.1V-Thinking/GLM-4.5V 把“领域特定奖励系统加课程采样多域 RL”系统化，展示了小模型通过 RL 超越大模型某些能力的可能（9B 对比 72B），并强调了奖励工程与跨域泛化，在 2025 年的多模态 RL 实践中具有代表性；它也为后续 GLM-4.6V、视觉 Agent 和可验证奖励研究提供了接口与开源组件。

### 7. 阅读路线与思考题

建议阅读顺序：先读摘要与引言，明确“预训练打底、RLCS 做多域 RL、领域奖励系统、GLM-4.1V-Thinking 与 4.5V 两个规模”；再读架构与位置编码部分，理解 3D 卷积、2D/3D-RoPE 与时间索引 token；随后读预训练数据与长上下文、SFT 长 CoT 冷启动；最后把 5.2 奖励系统、5.3 RLCS 与 6 节评测对照起来看。思考题：(1) 为什么多域 RL 比单域 RL 更难？一个域的验证器错误怎么会影响其他域？(2) 3D 卷积与时间索引 token 分别解决视频的什么问题？只用其中一种会缺失什么？(3) 2D-RoPE 与双三次插值的绝对位置嵌入在这里各起什么作用？为什么极端长宽比需要它们？(4) 论文报告 RL 最高约 7.3% 的提升，这个提升是如何衡量的？基准之外的推理能力如何验证？(5) RLCS 如何判断样本是“太简单”或“太难”？如果模型能力快速变化，静态课程会怎样？(6) 领域奖励系统中“共享函数、领域模块、单元测试”的设计分别降低哪些风险？(7) 9B 模型在 29 个基准上超过 72B 模型，这一结论可能受到哪些评测设置、数据污染或任务选择的影响？(8) GLM-4.5V 的 MoE 规模与 RL 配方之间是什么关系？若把 RL 去掉，模型还会保持同样排序吗？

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

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：64 · InternVL 3.5](../64-internvl-3.5/README.md) · [下一站：66 · MiniCPM-V →](../66-minicpm-v/README.md)
