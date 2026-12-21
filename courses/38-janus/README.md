# 38 · Janus

> P2 · 统一与全模态　｜　原始论文：**Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation**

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

## RTX 5090 实践任务

实现解耦视觉编码器：同一张 CIFAR-10 图像分别经过 understanding encoder 和 generation encoder，把两路 token 拼进共享 Transformer，验证两路梯度和输出 shape。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Show-o](../37-show-o/README.md) · [下一站：Qwen2.5-Omni →](../39-qwen2.5-omni/README.md)
