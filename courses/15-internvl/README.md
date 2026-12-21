# 15 · InternVL

> P1 · VLM 家族（扩展阅读）　｜　原始论文：**InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic Tasks**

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

## RTX 5090 实践任务

加载 InternVL-Chat 初代或 1.5 版本，做 OCR/VQA 推理；用 20-30 张图记录显存占用和响应时间。重点阅读官方 README 中数据与训练阶段的说明。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Qwen3-VL](../14-qwen3-vl/README.md) · [下一站：InternVL 1.5 →](../16-internvl-1.5/README.md)
