# 38 · Janus

> G · 生成模型（选修）　｜　选修　｜　主论文：**Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation**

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

Janus 指出“理解”和“生成”对视觉表征的要求不同，因此解耦两条视觉编码路径，再交给共享 Transformer 处理。

## 原始论文

- **标题**：Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation
- **作者**：Chengyue Wu, Xiaokang Chen, Zhiyu Wu, Yiyang Ma, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie, Xingkai Yu, Chong Ruan, Ping Luo
- **发表**：CVPR 2025（2024）
- **arXiv**：[abs/2410.13848](https://arxiv.org/abs/2410.13848)
- **PDF**：[arxiv.org/pdf/2410.13848](https://arxiv.org/pdf/2410.13848)

## 官方资源

- [官方代码（deepseek-ai/Janus）](https://github.com/deepseek-ai/Janus)
- [官方权重（Janus-1.3B）](https://huggingface.co/deepseek-ai/Janus-1.3B)
- [官方权重（Janus-Pro-1B）](https://huggingface.co/deepseek-ai/Janus-Pro-1B)

## 学习仓库与补充资料

- [Janus 官方仓库](https://github.com/deepseek-ai/Janus)
- [Janus-1.3B 模型卡](https://huggingface.co/deepseek-ai/Janus-1.3B)

## 读完要能回答

1. 为什么理解和生成可能需要不同的视觉编码器？
2. Janus 的共享 Transformer 如何处理两条视觉输入路径？
3. 解耦视觉编码与统一 token 空间矛盾吗？
4. 生成解码器如何把离散视觉 token 还原成图像？
5. Janus-Pro 在数据和模型规模上改进了什么？

## 机制实验（本地可跑）

实现解耦视觉编码器：同一张 CIFAR-10 图像分别经过 understanding encoder 和 generation encoder，把两路 token 拼进共享 Transformer，验证两路梯度和输出 shape。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Show-o](../37-show-o/README.md) · [下一站：语音识别基础：Mel 频谱、CTC/Attention、Whisper 与 wav2vec →](../speech-recognition/README.md)
