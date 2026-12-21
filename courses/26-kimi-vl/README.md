# 26 · Kimi-VL

> P1 · VLM 家族（扩展阅读）　｜　原始论文：**Kimi-VL Technical Report**

> **提示**：Kimi-VL-A3B 总参数量约 16B、激活约 2.8B；在 32GB 5090 上建议量化推理，不要直接跑 BF16 全量版本。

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

## RTX 5090 实践任务

在 5090 上用 4-bit 量化或官方支持的推理框架运行 Kimi-VL-A3B-Instruct；测试长文档、多图和 Agent 任务。记录吞吐、显存和是否触发 OOM。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Seed1.5-VL](../25-seed1.5-vl/README.md) · [下一站：Flamingo →](../27-flamingo/README.md)
