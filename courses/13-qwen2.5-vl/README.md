# 13 · Qwen2.5-VL

> P1 · VLM 家族（扩展阅读）　｜　原始论文：**Qwen2.5-VL Technical Report**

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

## RTX 5090 实践任务

本地部署 Qwen2.5-VL-7B-Instruct，完成三个任务：中文文档 OCR、表格问答、物体定位。与 Qwen2-VL 在 100 条评测上比较准确率、显存和 p95 延迟。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Qwen2-VL](../12-qwen2-vl/README.md) · [下一站：Qwen3-VL →](../14-qwen3-vl/README.md)
