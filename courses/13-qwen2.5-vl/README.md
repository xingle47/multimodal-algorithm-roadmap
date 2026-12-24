# 13 · Qwen2.5-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Qwen2.5-VL Technical Report**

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

Qwen2.5-VL 是 2025 年开源 VLM 的重要基线，文档解析、视觉定位、视频理解和 GUI Agent 都有覆盖。

## 原始论文

- **标题**：Qwen2.5-VL Technical Report
- **作者**：Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge 等（Qwen Team）
- **发表**：arXiv preprint / 技术报告（2025）
- **arXiv**：[abs/2502.13923](https://arxiv.org/abs/2502.13923)
- **PDF**：[arxiv.org/pdf/2502.13923](https://arxiv.org/pdf/2502.13923)

## 官方资源

- [官方代码（QwenLM/Qwen2.5-VL）](https://github.com/QwenLM/Qwen2.5-VL)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)
- [官方权重（Qwen2.5-VL-7B-Instruct）](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)

## 学习仓库与补充资料

- [Qwen2.5-VL 官方仓库](https://github.com/QwenLM/Qwen2.5-VL)
- [Qwen3-VL cookbooks（后续版本的实战示例）](https://github.com/QwenLM/Qwen3-VL/tree/main/cookbooks)

## 读完要能回答

1. ViT 中的 window attention 如何降低高分辨率图像的注意力开销？
2. 动态 FPS 和绝对时间 token 是怎样处理视频的？
3. 文档解析、定位、GUI Agent 分别用什么输入/输出格式？
4. 为什么 Qwen2.5-VL 适合做长视频理解？
5. Qwen2.5-VL 到 Qwen3-VL 的架构升级是什么？

## 机制实验（本地可跑）

本地部署 Qwen2.5-VL-7B-Instruct，完成三个任务：中文文档 OCR、表格问答、物体定位。与 Qwen2-VL 在 100 条评测上比较准确率、显存和 p95 延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Qwen2-VL](../12-qwen2-vl/README.md) · [下一站：Qwen3-VL →](../14-qwen3-vl/README.md)
