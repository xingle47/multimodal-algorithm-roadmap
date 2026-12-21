# 11 · Qwen-VL

> P1 · VLM 家族（扩展阅读）　｜　原始论文：**Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond**

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [最小 PyTorch 核心实现（逐行注释）](impl/core.py)
- [可复跑实验](impl/run.py)
- [真实运行结果](impl/results.md)
- [本地官方/参考 PyTorch 源码](code)
- [源码来源、commit 与许可](code/SOURCES.md)
- [论文中英双语精读](paper/bilingual.md)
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

## RTX 5090 实践任务

在 5090 上加载 Qwen-VL-Chat（或量化的同系列模型），测试 OCR 和视觉定位。准备 30 张中文票据/图表/截图，记录输出格式和失败模式。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：VLM 入门综述](../10-vlm-survey/README.md) · [下一站：Qwen2-VL →](../12-qwen2-vl/README.md)
