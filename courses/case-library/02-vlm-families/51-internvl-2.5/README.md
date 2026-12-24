# 51 · InternVL 2.5

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling**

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

InternVL 2.5 把改进拆成 model、data 和 test-time scaling 三条线，并推出多尺寸模型，便于做对照实验。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

InternVL 2.5 的主线是把性能提升拆成 model scaling、data scaling、test-time scaling 三条线，并引入 MPO（Multimodal Preference Optimization）训练。它要回答：如何组合更大的模型与更高质量的图文数据？如何让模型学会“在多个候选中选更好的回答”，而不只是拟合标准答案？测试时多采样、重排或投票如何提升可靠性？课程让你能解释这三种 scaling 分别指什么，MPO 解决什么问题，多尺寸模型如何帮助部署，以及为什么数据质量比单纯堆量更重要。

机制实验不复现生成式大模型，而是把 MPO 的偏好思想压缩成一个图文打分器：每张图配一个正确类文本和一个错误类文本，训练模型让正确文本得分高于错误文本。

## 2. 前置知识

余弦相似度、sigmoid 与 log-sigmoid；二分类/排序思想；交叉熵；文本嵌入与字符级 token；padding mask 与 masked mean pooling；对比学习；强化学习/偏好优化中的“chosen/rejected”对。定义上，余弦相似度 $\cos(u,v)=u\cdot v/(\|u\|\cdot\|v\|)$ 只看方向；$\mathrm{sigmoid}(z)=1/(1+e^{-z})$，$\log\sigma(z)$ 是把“分数差”变成概率对数。偏好训练的目标是最大化正确候选相对错误候选的胜率。

## 3. 核心概念与公式

图像编码器输出 $v\in\mathbb{R}^D$，文本编码器输出 $t\in\mathbb{R}^D$（本课 $D=64$）。打分 $s=\cos(v,t)$。对同一张图，记正确文本得分为 $s^+$，错误文本得分为 $s^-$，$\beta$ 为温度系数，损失为 $L=-\log\sigma(\beta(s^+-s^-))=\log(1+\exp(-\beta(s^+-s^-)))$。当 $s^+-s^-$ 为正且越大，loss 越小；为负时损失迅速增大。$\beta$ 控制“惩罚的陡峭程度”：越大，对负间隔的惩罚越强、梯度越尖锐；越小，目标越平缓。实现中 mpo_loss 对 batch 取平均。

文本表示用字符级 embedding：token_ids 形状 $(B,L)$，embedding 后 $(B,L,D)$；mask 形状 $(B,L)$，masked mean 为 $t=\sum_i m_i\cdot e_i/\sum_i m_i$，形状 $(B,D)$，再经过两层 MLP（中间 GELU）。图像经三层卷积和全局平均池化得到 $(B,D)$。

评估用“10 类匹配排名准确率”：把每张测试图与 10 个类别 prompt 都计算 cosine，取最高分对应的类别，与真实标签比较。它衡量的是相对排序能力，不是生成答案的准确率。

## 4. 模型结构 / 算法流程与数据流

`core.py` 中：ImageEncoder 用 $\mathrm{Conv2d}(3,32,\mathrm{s2})\to\mathrm{BN}\to\mathrm{ReLU}\to\mathrm{Conv2d}(32,64,\mathrm{s2})\to\mathrm{BN}\to\mathrm{ReLU}\to\mathrm{Conv2d}(64,D)\to\mathrm{ReLU}\to\mathrm{AdaptiveAvgPool2d}(1,1)$ $\to$ flatten，输出 $(B,D)$。TextEncoder 用 $\mathrm{embedding}(\mathrm{vocab},D)+\text{masked mean}+\mathrm{Linear}(D,D)\to\mathrm{GELU}\to\mathrm{Linear}(D,D)$。MiniMPO.score 返回 $(B,)$ 余弦分数，供损失和排名使用。

`run.py` 的 make_text_batch 把 10 条 prompt（格式 “a photo of a {class}”）按字符构建词表并 padding，得到 prompt_ids/prompt_mask。训练每步随机抽 32 张图，chosen 为真实类别 prompt，rejected 为随机非同类 prompt（标签加随机非零偏移后取模）；分别算 chosen_scores 和 rejected_scores，再优化 mpo_loss。评估时把图像 repeat_interleave 10 次、prompt repeat $B$ 次，score 后 $\mathrm{view}(B,10)$，argmax 得预测类别。

真实 InternVL 2.5 的 MPO 作用在模型生成的回答上，配合参考模型/偏好数据等；本课没有 reference model、没有生成式 LLM、也没有实现 test-time scaling，只用余弦打分和类别 prompt 保留“相对偏好”的核心目标。

## 5. 训练目标与推理流程

本课用 AdamW，lr=2e-3，weight_decay=1e-4，batch=32，500 steps，$\beta=10.0$；模型 66,176 参数。运行结果：step=0000 时 ranking_acc=0.0957（接近 10 类随机猜测的 10%），step=500 时 0.3594，耗时 3.67s；中间 loss 在 0.39–0.62 间波动。它说明偏好损失确实把 10 类匹配能力从随机水平拉了上来，但模型小、文本编码器简单、步数少，不能代表大模型 MPO 的效果。

在真实生成式 VLM 里，训练通常是把“chosen 回答”和“rejected 回答”构造为序列，用它们在该模型下的对数概率差构造偏好损失（类似 DPO/偏好优化），必要时加参考模型约束；推理则给定图像和问题生成回答。测试时缩放（test-time scaling）指推理阶段多采样、自一致性/投票、重排或验证器筛选，用额外计算换取更可靠的答案。它不改变模型参数，但会增加延迟与调用成本，需要设置预算。

## 6. 关键设计取舍与常见误区

第一，分类和偏好不是一回事。分类只要求给固定类别打分；偏好要求对两个候选排序。偏好数据可以是人类偏好、奖励模型分数、或规则/验证器构造的 chosen/rejected 对。本课把“正确类文本 vs 随机错误类文本”当作偏好对，任务被大幅简化，随机负类通常很容易区分。

第二，负样本质量决定收益。随机错误类别可能明显不相关，模型容易学会；若 rejected 换成模型真实误解或高相似度错误答案，训练会更难也更有用。数据质量/难度直接影响偏好优化收益，这也是 data scaling 强调“质量”的原因。

第三，$\beta$ 不是越大越好。$\beta$ 过大时，梯度对未达标样本很尖锐，训练可能不稳定；过小时，间隔不足的样本惩罚弱，偏好区分力上不去。需要结合学习率、损失定义（是否除以 batch、是否有 reference）调参。

第四，test-time scaling 与训练不是替代关系。它用推理算力换质量，若基础模型/数据不够强，投票也无法弥补；并且多采样会显著增加延迟和显存。

第五，不要把本课的 35.94% 当成 InternVL 2.5 的指标，也不要把 MPO 等同于“只学格式”。真正的多模态偏好优化需要高质量候选和可靠的评判信号；本课只做 10 类匹配排名，没有开放域生成。

## 7. 与本课机制实验的对应

函数对应：ImageEncoder、TextEncoder 分别得到图像/文本向量；MiniMPO.score 计算余弦；mpo_loss 实现 $-\mathrm{logsigmoid}(\beta\cdot(\text{chosen}-\text{rejected}))$；`run.py` 的 make_text_batch、ranking_accuracy、main 完成文本构造、训练和评估。数据流形状：图像 $(B,3,32,32)$ $\to$ $(B,64)$，文本 $(B,L)$ $\to$ $(B,64)$，分数 $(B,)$，排名时 $(B,10)$。

结果（本地 results.md）：params=66,176；初始 ranking_acc=0.0957，最终 0.3594；500 steps、$\beta=10.0$、3.67s。可做消融：$\beta$ 取 1/5/10/20，比较收敛与稳定性；把 rejected 换成高相似度类别或模型自身错例；对比用交叉熵直接训练 10 类分类器与用偏好损失训练的差异。

## 8. 自测与论文阅读提示

自测：1）MPO 与交叉熵分类的目标差异是什么？2）为什么 chosen 与 rejected 的分数差越大 loss 越小？3）$\beta$ 过大或过小会怎样？4）rejected 换成模型真实错误回答会有什么不同？5）test-time scaling 如何提升 VLM 的可靠性？6）数据质量为何影响偏好优化？

阅读论文时，先看 model scaling、data scaling、test-time scaling 的划分与各自含义；再看 MPO 的数据构造、损失与训练细节；留意多尺寸模型（不同参数量）的对照与部署取舍；最后看评测与局限。论文中的具体数值请回到原文核对，本课不转述未核实指标。论文页面：https://arxiv.org/abs/2412.05271

## 原始论文

- **标题**：Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling
- **作者**：Zhe Chen 等（InternVL Team）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2412.05271](https://arxiv.org/abs/2412.05271)
- **PDF**：[arxiv.org/pdf/2412.05271](https://arxiv.org/pdf/2412.05271)

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL2.5-8B）](https://huggingface.co/OpenGVLab/InternVL2_5-8B)

## 学习仓库与补充资料

- [InternVL 官方 README 与模型列表](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. Model scaling、data scaling 和 test-time scaling 分别指什么？
2. MPO（Multimodal Preference Optimization）解决什么问题？
3. 多尺寸模型如何帮助选择部署方案？
4. 为什么说数据质量比单纯增加数据量更重要？
5. InternVL 2.5 的性能提升来自哪些部分？

## 机制实验（本地可跑）

在 5090 上跑 InternVL2_5-8B，做一个 100 条的 OCR/图表评测；如果资源允许，对比 original 与 MPO 版本，记录准确率与输出风格差异。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：50 · InternVL 1.5](../50-internvl-1.5/README.md) · [下一站：52 · InternVL3 →](../52-internvl3/README.md)
