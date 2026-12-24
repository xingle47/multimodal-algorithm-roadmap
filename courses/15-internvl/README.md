# 15 · InternVL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks**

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

InternVL 把视觉编码器放大到 6B 级别，并系统研究视觉基础模型与语言模型的对齐。它的问题意识和数据/训练配方值得读。

## 原始论文

- **标题**：InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks
- **作者**：Zhe Chen 等（OpenGVLab / Shanghai AI Laboratory）
- **发表**：CVPR 2024 (Oral)（2024）
- **arXiv**：[abs/2312.14238](https://arxiv.org/abs/2312.14238)
- **PDF**：[arxiv.org/pdf/2312.14238](https://arxiv.org/pdf/2312.14238)

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)

## 学习仓库与补充资料

- [InternVL 官方 README 与训练配置](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. InternVL 为什么把视觉编码器做到 6B？缩放视觉侧有什么收益和代价？
2. 视觉编码器和 LLM 如何对齐？
3. InternVL 在 OCR、图表和文档任务上的优势来自哪里？
4. 与 CLIP、BLIP-2、LLaVA 相比，它的训练目标是什么？
5. 大视觉编码器的推理成本如何控制？

## 机制实验（本地可跑）

加载 InternVL-Chat 初代或 1.5 版本，做 OCR/VQA 推理；用 20-30 张图记录显存占用和响应时间。重点阅读官方 README 中数据与训练阶段的说明。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Qwen3-VL](../14-qwen3-vl/README.md) · [下一站：InternVL 1.5 →](../16-internvl-1.5/README.md)
