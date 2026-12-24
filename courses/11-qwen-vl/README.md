# 11 · Qwen-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond**

## 先修

无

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

Qwen 系列 VLM 的起点。重点看它如何处理高分辨率、视觉定位、OCR 和中文场景。

## 原始论文

- **标题**：Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond
- **作者**：Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, Jingren Zhou
- **发表**：arXiv preprint / 技术报告（2023）
- **arXiv**：[abs/2308.12966](https://arxiv.org/abs/2308.12966)
- **PDF**：[arxiv.org/pdf/2308.12966](https://arxiv.org/pdf/2308.12966)

## 官方资源

- [官方代码（QwenLM/Qwen-VL）](https://github.com/QwenLM/Qwen-VL)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)
- [官方权重（Qwen-VL-Chat）](https://huggingface.co/Qwen/Qwen-VL-Chat)

## 学习仓库与补充资料

- [Qwen-VL 官方示例](https://github.com/QwenLM/Qwen-VL)
- [LLaMA-Factory 的 Qwen-VL 微调支持](https://github.com/hiyouga/LLaMA-Factory)

## 读完要能回答

1. 视觉编码器、position-aware vision-language adapter 和语言模型怎样组合？
2. 定位（grounding）任务是如何通过坐标文本表示的？
3. Qwen-VL 如何提升中文 OCR 和表格/文档理解？
4. 与 CLIP + LLM 的简单拼接相比，它的多模态预训练多了什么？
5. Qwen-VL 到 Qwen2-VL 的演进方向是什么？

## 机制实验（本地可跑）

在 5090 上加载 Qwen-VL-Chat（或量化的同系列模型），测试 OCR 和视觉定位。准备 30 张中文票据/图表/截图，记录输出格式和失败模式。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：VLM 入门综述](../10-vlm-survey/README.md) · [下一站：Qwen2-VL →](../12-qwen2-vl/README.md)
