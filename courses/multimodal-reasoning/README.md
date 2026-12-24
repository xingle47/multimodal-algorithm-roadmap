# MM8 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票

> T · 多模态推理（选修）　｜　选修　｜　主论文：**V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs**

> **提示**：推理不是“让模型多想”这么简单：要和评测、视觉输入分辨率和搜索策略一起做对照。

## 先修

MM4 · 多模态评测：指标、分层、异常样本与置信区间

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

更高分辨率、更多推理步数和更好的视觉搜索经常比换一个语言模型更能提升多模态推理。你需要区分“模型知识不够”和“看漏了细节”，并学会用自洽投票、视觉裁剪和搜索策略控制质量-延迟权衡。

## 原始论文

- **标题**：V*: Guided Visual Search as a Core Mechanism in Multimodal LLMs
- **作者**：Penghao Wu, Saining Xie
- **发表**：CVPR 2024（2024）
- **arXiv**：[abs/2312.14135](https://arxiv.org/abs/2312.14135)
- **PDF**：[arxiv.org/pdf/2312.14135](https://arxiv.org/pdf/2312.14135)

## 扩展论文

- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (2201.11903)](https://arxiv.org/abs/2201.11903)
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models (2203.11171)](https://arxiv.org/abs/2203.11171)
- [Visual Sketchpad: Sketching as a Visual Chain of Thought for Multimodal Language Models (2406.09403)](https://arxiv.org/abs/2406.09403)
- [MathVista: Evaluating Mathematical Reasoning of Foundation Models in Visual Contexts (2310.02255)](https://arxiv.org/abs/2310.02255)
- [Set-of-Mark Prompting Unleashes Extraordinary Visual Grounding in GPT-4V (2310.11441)](https://arxiv.org/abs/2310.11441)

## 官方资源

- [V* 项目页](https://vstar-seal.github.io/)
- [V* 代码仓库](https://github.com/penghao-wu/vstar)

## 学习仓库与补充资料

- [Visual Sketchpad](https://github.com/SamsungLabs/Visual-Sketchpad)
- [V* 在线 Demo](https://huggingface.co/spaces/craigwu/vstar)

## 读完要能回答

1. 视觉搜索和 CoT 的区别是什么？各自什么时候有用？
2. 多模态 CoT 为什么容易产生“看似合理但与图像无关”的推理解释？
3. 自洽投票在生成式答案上如何实现？什么时候会放大系统性偏差？
4. 视觉裁剪/视觉提示（visual prompt）如何改变输入 token 和模型注意力？
5. 测试时扩展的成本模型是什么？多采几个样本值得吗？
6. 如何判断一个错误来自语言先验、视觉编码、分辨率还是推理步骤？

## 机制实验（本地可跑）

实现一个简化的“看哪里”循环：用注意力图/网格打分选出若干候选裁剪区域，对每个区域生成答案，再用自洽投票或验证器选择；在一个合成的高分辨率计数/定位任务上对比单次回答、随机裁剪和视觉搜索。实现自洽投票和置信度校准，报告准确率-调用次数曲线。

## 真实任务（作品集）

选 50 张高分辨率图表/截图，比较 Qwen2.5-VL-7B 单次、多裁剪搜索和 3 路自洽投票的准确率、视觉 token 数、p95 延迟；记录收益集中在哪类题、成本增加了多少。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：GUI Agent：屏幕理解、GUI Grounding 与长程操作](../gui-agent/README.md) · [下一站：ResNet →](../02-resnet/README.md)
