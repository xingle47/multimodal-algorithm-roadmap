# 12 · Qwen2-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution**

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

Qwen2-VL 的 dynamic resolution 和 M-RoPE 是后续 Qwen-VL 系列的基础，也代表了“任意分辨率”这条路线。

## 原始论文

- **标题**：Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution
- **作者**：Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai 等（Qwen Team）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2409.12191](https://arxiv.org/abs/2409.12191)
- **PDF**：[arxiv.org/pdf/2409.12191](https://arxiv.org/pdf/2409.12191)

## 官方资源

- [官方代码（QwenLM/Qwen2-VL）](https://github.com/QwenLM/Qwen2-VL)
- [官方文档（Qwen 文档）](https://qwen.readthedocs.io/en/latest/)
- [官方权重（Qwen2-VL-7B-Instruct）](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct)

## 学习仓库与补充资料

- [Qwen2-VL 官方示例与训练脚本](https://github.com/QwenLM/Qwen2-VL)
- [LLaMA-Factory 的 Qwen2-VL 微调支持](https://github.com/hiyouga/LLaMA-Factory)

## 读完要能回答

1. dynamic resolution 是怎样把不同长宽比的图像变成动态视觉 token 的？
2. M-RoPE 如何编码文本/图像/视频的位置？
3. Naive Dynamic Resolution 相比固定切图有什么优势与代价？
4. 视频输入如何抽帧、编码和限制 token 数？
5. 动态 token 数对显存和吞吐有什么影响？

## 机制实验（本地可跑）

在 5090 上用 vLLM 部署 Qwen2-VL-7B-Instruct（优先 AWQ），测试不同分辨率图片、OCR 和视频抽帧；记录视觉 token 数、显存和 p95 延迟。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Qwen-VL](../11-qwen-vl/README.md) · [下一站：Qwen2.5-VL →](../13-qwen2.5-vl/README.md)
