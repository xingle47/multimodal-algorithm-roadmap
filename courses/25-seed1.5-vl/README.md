# 25 · Seed1.5-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Seed1.5-VL Technical Report**

> **提示**：官方仓库目前更偏示例与 API；是否能下载完整权重以仓库为准。5090 实践重点是复现小规模对照与读配方。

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

## 机制实验（本地可跑）

先读官方仓库的样例并确认权重/API 的开放范围；如果可调用，跑一组 OCR/图表/视频对比。不要因为拿不到大权重就跳过架构和数据部分的阅读。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：PaliGemma](../24-paligemma/README.md) · [下一站：Kimi-VL →](../26-kimi-vl/README.md)
