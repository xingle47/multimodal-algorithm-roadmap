# MM5 · 多模态对齐与偏好优化：RLHF、DPO、GRPO

> M3 · 数据、评测与对齐　｜　必修　｜　主论文：**Direct Preference Optimization: Your Language Model is Secretly a Reward Model**

> **提示**：先读完 DPO 公式和 RLHF 目标再跑 TRL；不要只照抄配置文件。

## 先修

MM4 · 多模态评测：指标、分层、异常样本与置信区间

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

SFT 只告诉模型“像什么答案”，对齐告诉模型“两个答案里哪个更好”。多模态模型要处理幻觉、拒答、格式、事实性和推理质量，偏好优化是把这些要求变成训练信号的核心方法。

## 原始论文

- **标题**：Direct Preference Optimization: Your Language Model is Secretly a Reward Model
- **作者**：Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn
- **发表**：NeurIPS 2023（2023）
- **arXiv**：[abs/2305.18290](https://arxiv.org/abs/2305.18290)
- **PDF**：[arxiv.org/pdf/2305.18290](https://arxiv.org/pdf/2305.18290)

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

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：多模态评测：指标、分层、异常样本与置信区间](../multimodal-evaluation/README.md) · [下一站：扩散模型基础：DDPM/DDIM、Score 与 Guidance →](../diffusion-models/README.md)
