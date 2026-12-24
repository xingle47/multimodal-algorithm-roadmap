# 26 · Kimi-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Kimi-VL Technical Report**

> **提示**：Kimi-VL-A3B 总参数量约 16B、激活约 2.8B；在 32GB 5090 上建议量化推理，不要直接跑 BF16 全量版本。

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

Kimi-VL 以 MoE、长上下文和 Agent 能力为特色，展示了高效激活参数路线的另一种 VLM 设计。

## 原始论文

- **标题**：Kimi-VL Technical Report
- **作者**：Kimi Team（Moonshot AI）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2504.07491](https://arxiv.org/abs/2504.07491)
- **PDF**：[arxiv.org/pdf/2504.07491](https://arxiv.org/pdf/2504.07491)

## 官方资源

- [官方代码（MoonshotAI/Kimi-VL）](https://github.com/MoonshotAI/Kimi-VL)
- [官方权重（Kimi-VL-A3B-Instruct）](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)

## 学习仓库与补充资料

- [Kimi-VL 官方 README](https://github.com/MoonshotAI/Kimi-VL)
- [Kimi-VL 官方模型卡](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct)

## 读完要能回答

1. Kimi-VL 的 MoonViT 如何支持原生分辨率输入？
2. MoE 语言侧激活 2.8B 参数意味着什么？
3. 长上下文多图/视频理解如何实现？
4. Kimi-VL 的 Agent 能力在论文中如何评测？
5. 效率、长上下文和推理能力之间的取舍是什么？

## 机制实验（本地可跑）

在 5090 上用 4-bit 量化或官方支持的推理框架运行 Kimi-VL-A3B-Instruct；测试长文档、多图和 Agent 任务。记录吞吐、显存和是否触发 OOM。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Seed1.5-VL](../25-seed1.5-vl/README.md) · [下一站：ImageBind →](../29-imagebind/README.md)
