# 25 · Seed1.5-VL

> P1 · VLM 家族（扩展阅读）　｜　原始论文：**Seed1.5-VL Technical Report**

> **提示**：官方仓库目前更偏示例与 API；是否能下载完整权重以仓库为准。5090 实践重点是复现小规模对照与读配方。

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

Seed1.5-VL 展示原生分辨率 SeedViT、MoE 语言模型和超大规模多模态预训练的组合，覆盖图像、视频、GUI 和游戏。

## 原始论文

- **标题**：Seed1.5-VL Technical Report
- **作者**：Dong Guo, Faming Wu, Feida Zhu 等（ByteDance Seed）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2505.07062](https://arxiv.org/abs/2505.07062)
- **PDF**：[arxiv.org/pdf/2505.07062](https://arxiv.org/pdf/2505.07062)

## 官方资源

- [官方代码/示例（ByteDance-Seed/Seed1.5-VL）](https://github.com/ByteDance-Seed/Seed1.5-VL)
- [官方项目页](https://seed.bytedance.com/tech/seed1_5_vl)

## 学习仓库与补充资料

- [Seed1.5-VL 官方仓库](https://github.com/ByteDance-Seed/Seed1.5-VL)
- [Seed1.5-VL 官方项目页](https://seed.bytedance.com/tech/seed1_5_vl)

## 读完要能回答

1. SeedViT 如何处理任意长宽比的原生分辨率？
2. 为什么语言侧采用 MoE，只激活 20B 参数？
3. 3T tokens 的多模态预训练数据如何配比？
4. 图像、视频、GUI、游戏任务如何统一成序列建模？
5. 模型能力与推理成本之间如何权衡？

## RTX 5090 实践任务

先读官方仓库的样例并确认权重/API 的开放范围；如果可调用，跑一组 OCR/图表/视频对比。不要因为拿不到大权重就跳过架构和数据部分的阅读。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：PaliGemma](../24-paligemma/README.md) · [下一站：Kimi-VL →](../26-kimi-vl/README.md)
