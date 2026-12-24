# 21 · MiniCPM-V

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**MiniCPM-V: A GPT-4V Level MLLM on Your Phone**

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

MiniCPM-V 关注端侧和高效多模态理解，适合研究小参数模型如何做高分辨率图像、视频和 OCR。

## 原始论文

- **标题**：MiniCPM-V: A GPT-4V Level MLLM on Your Phone
- **作者**：Tianyu Yu, Yuan Yao 等（OpenBMB / 清华大学等）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2408.01800](https://arxiv.org/abs/2408.01800)
- **PDF**：[arxiv.org/pdf/2408.01800](https://arxiv.org/pdf/2408.01800)

## 官方资源

- [官方代码（OpenBMB/MiniCPM-V）](https://github.com/OpenBMB/MiniCPM-V)
- [官方权重（MiniCPM-V 2.6）](https://huggingface.co/openbmb/MiniCPM-V-2_6)

## 学习仓库与补充资料

- [MiniCPM-V 官方 README 与模型列表](https://github.com/OpenBMB/MiniCPM-V)
- [MiniCPM-V 的量化/端侧部署说明](https://github.com/OpenBMB/MiniCPM-V)

## 读完要能回答

1. MiniCPM-V 如何在较小参数下处理高分辨率图像？
2. 自适应视觉编码和 token 压缩的取舍是什么？
3. 端侧部署需要关注哪些指标：显存、延迟、功耗？
4. MiniCPM-V 的 OCR/多图/视频能力分别依赖什么设计？
5. 8B 级 VLM 在 5090 上与 72B 模型的能力边界在哪？

## 机制实验（本地可跑）

在 5090 上运行 MiniCPM-V-2_6 的 int4 版本，测试多图、视频和 OCR；记录显存与延迟，并与 Qwen2.5-VL-7B 做 20 条样本对比。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：GLM-4.1V / GLM-4.5V](../20-glm-4.1v-4.5v/README.md) · [下一站：MiniCPM-V 4.5 →](../22-minicpm-v-4.5/README.md)
