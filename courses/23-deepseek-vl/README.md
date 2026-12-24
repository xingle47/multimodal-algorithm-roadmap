# 23 · DeepSeek-VL

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**DeepSeek-VL: Towards Real-World Vision-Language Understanding**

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

DeepSeek-VL 关注真实世界场景下的图文理解，混合视觉编码器、OCR 和网页数据配方都值得看。

## 原始论文

- **标题**：DeepSeek-VL: Towards Real-World Vision-Language Understanding
- **作者**：Haoyu Lu, Wen Liu, Bo Zhang 等（DeepSeek-AI）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2403.05525](https://arxiv.org/abs/2403.05525)
- **PDF**：[arxiv.org/pdf/2403.05525](https://arxiv.org/pdf/2403.05525)

## 官方资源

- [官方代码（deepseek-ai/DeepSeek-VL）](https://github.com/deepseek-ai/DeepSeek-VL)
- [官方权重（DeepSeek-VL-7B-Chat）](https://huggingface.co/deepseek-ai/deepseek-vl-7b-chat)
- [后续版本代码（DeepSeek-VL2）](https://github.com/deepseek-ai/DeepSeek-VL2)
- [后续版本权重（DeepSeek-VL2）](https://huggingface.co/deepseek-ai/deepseek-vl2)

## 学习仓库与补充资料

- [DeepSeek-VL 官方 README](https://github.com/deepseek-ai/DeepSeek-VL)
- [DeepSeek-VL2 官方 README](https://github.com/deepseek-ai/DeepSeek-VL2)

## 读完要能回答

1. 为什么用 SigLIP + SAM/其他视觉编码器混合？
2. 高分辨率图像如何避免视觉 token 爆炸？
3. 网页截图、OCR、图表数据在预训练中如何构造？
4. DeepSeek-VL2 的 MoE 视觉-语言架构改进了什么？
5. 真实世界数据比学术 benchmark 多覆盖了哪些难点？

## 机制实验（本地可跑）

跑 DeepSeek-VL-7B-Chat 做 OCR、图表和网页截图理解；准备 30 张真实截图，与 Qwen2.5-VL-7B 做定性对比。若显存允许，尝试 DeepSeek-VL2 的量化版本。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：MiniCPM-V 4.5](../22-minicpm-v-4.5/README.md) · [下一站：PaliGemma →](../24-paligemma/README.md)
