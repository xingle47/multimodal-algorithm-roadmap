# MM4 · 多模态评测：指标、分层、异常样本与置信区间

> M3 · 数据、评测与对齐　｜　必修　｜　主论文：**MMBench: Is Your Multi-modal Model an All-around Player?**

> **提示**：评测课不要求你刷完所有榜单；完成标准是能独立设计一个别人能复现的小评测协议。

## 先修

08 · LLaVA

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

“我的模型更强”必须落在可复现的评测协议上。多模态评测比文本评测更容易受 prompt、分辨率、选项顺序、judge 偏差和数据泄漏影响；算法岗必须能自己设计小评测集、做分桶和统计显著性。

## 原始论文

- **标题**：MMBench: Is Your Multi-modal Model an All-around Player?
- **作者**：Yuan Liu 等（OpenCompass / 上海 AI Lab）
- **发表**：ECCV 2024（2024）
- **arXiv**：[abs/2307.06281](https://arxiv.org/abs/2307.06281)
- **PDF**：[arxiv.org/pdf/2307.06281](https://arxiv.org/pdf/2307.06281)

## 扩展论文

- [MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark (2311.16502)](https://arxiv.org/abs/2311.16502)
- [MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts (2310.02255)](https://arxiv.org/abs/2310.02255)
- [HallusionBench: An Advanced Diagnostic Suite for Entangled Language Hallucination and Visual Illusion (2310.14566)](https://arxiv.org/abs/2310.14566)
- [Evaluating Object Hallucination in Large Vision-Language Models (2305.10355)](https://arxiv.org/abs/2305.10355)
- [Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis (2405.21075)](https://arxiv.org/abs/2405.21075)
- [LongVideoBench: A Benchmark for Long-context Interleaved Video-Language Understanding (2406.16858)](https://arxiv.org/abs/2406.16858)

## 官方资源

- [MMBench 官方仓库](https://github.com/open-compass/MMBench)
- [VLMEvalKit（多模态评测工具）](https://github.com/open-compass/VLMEvalKit)
- [MMMU 官方仓库](https://github.com/MMMU-Benchmark/MMMU)
- [HallusionBench 官方仓库](https://github.com/tianyi-lab/HallusionBench)

## 学习仓库与补充资料

- [LMMs-Eval](https://github.com/lmms-lab/LMMs-Eval)
- [OpenCompass](https://github.com/open-compass/opencompass)
- [论文阅读与评测笔记：POPE](https://github.com/AoiDragon/POPE)

## 读完要能回答

1. 准确率、宏平均、选项循环评测（circular eval）分别解决什么问题？
2. 为什么需要用固定 prompt 模板和相同分辨率做公平比较？
3. LLM-as-a-judge 的偏差从哪里来？怎样校准和抽查？
4. 自助法 bootstrap 置信区间怎么计算？为什么不能只看 0.1% 的小数点提升？
5. 怎样按题型/分辨率/语言/图像类型分桶，发现总体分数掩盖的失败？
6. 数据泄漏、评测集污染和训练数据重叠怎样检测？
7. 多模态幻觉评测与一般问答准确率的区别是什么？

## 机制实验（本地可跑）

实现评测结果聚合器：读取 JSONL 预测，计算 per-category 准确率、宏平均、bootstrap 95% CI、拒答率和幻觉率；对同一份模型输出做 circular eval 和对不同 judge prompt 的敏感性分析。用含 20 条陷阱样本的本地小评测集演示“总分不变但分桶变差”。

## 真实任务（作品集）

选一个 2B-7B VLM，在 MMBench-MMMU-MathVista-HallusionBench 中选两个基准各抽 50-100 条，用统一 prompt 评测；保存原始输出、分层指标、置信区间、10 个失败样例和 p95 延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：多模态数据工程：过滤、去重、配比与许可](../multimodal-data/README.md) · [下一站：多模态对齐与偏好优化：RLHF、DPO、GRPO →](../multimodal-alignment/README.md)
