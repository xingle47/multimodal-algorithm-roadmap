# 36 · Florence-2

> P2 · 统一与全模态　｜　原始论文：**Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks**

> **提示**：Microsoft 没有单独维护的 Florence-2 PyTorch 训练仓库；官方权重和 PyTorch 推理实现由 Hugging Face Transformers 提供。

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

Florence-2 用统一 seq2seq 模型和任务 prompt 处理 caption、检测、分割、OCR 等多任务，是“一个模型多种视觉任务”的代表。

## 原始论文

- **标题**：Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks
- **作者**：Bin Xiao, Haiping Wu, Weijian Xu, Xiyang Dai, Houdong Hu, Yumao Lu, Michael Zeng, Ce Liu, Lu Yuan
- **发表**：CVPR 2024（2024）
- **arXiv**：[abs/2311.06242](https://arxiv.org/abs/2311.06242)
- **PDF**：[arxiv.org/pdf/2311.06242](https://arxiv.org/pdf/2311.06242)

## 官方资源

- [官方权重（Florence-2-base）](https://huggingface.co/microsoft/Florence-2-base)
- [官方技术文档（Hugging Face Florence-2）](https://huggingface.co/docs/transformers/en/model_doc/florence2)
- [官方实现路径（Transformers Florence-2）](https://github.com/huggingface/transformers/tree/main/src/transformers/models/florence2)

## 学习仓库与补充资料

- [Transformers Florence-2 文档](https://huggingface.co/docs/transformers/en/model_doc/florence2)
- [Florence-2 模型卡](https://huggingface.co/microsoft/Florence-2-base)

## 读完要能回答

1. Florence-2 如何用文本 prompt 切换视觉任务？
2. seq2seq 输出如何同时表示 caption、检测框、分割和 OCR？
3. 为什么统一输出格式比多个任务头更适合多任务？
4. 任务 prompt/任务 token 的表示方式是什么？
5. Florence-2 的限制在哪里？

## RTX 5090 实践任务

实现任务 prompt token + 简单 seq2seq 头：给定不同 task token，在 CIFAR-10 小样本上分别做分类/描述式输出，验证任务切换。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Molmo & PixMo](../35-molmo/README.md) · [下一站：Show-o →](../37-show-o/README.md)
