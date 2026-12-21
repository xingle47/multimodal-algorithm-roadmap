# 06 · BLIP

> P1 · 跨模态基础　｜　原始论文：**BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation**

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

BLIP 用统一框架同时做理解与生成，并通过 CapFilt 自举数据。它连接了 CLIP 式对比学习和生成式 VLM。

## 原始论文

- **标题**：BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation
- **作者**：Junnan Li, Dongxu Li, Caiming Xiong, Steven Hoi
- **发表**：ICML 2022（2022）
- **arXiv**：[abs/2201.12086](https://arxiv.org/abs/2201.12086)
- **PDF**：[arxiv.org/pdf/2201.12086](https://arxiv.org/pdf/2201.12086)

## 官方资源

- [官方代码（salesforce/BLIP）](https://github.com/salesforce/BLIP)
- [官方框架（salesforce/LAVIS）](https://github.com/salesforce/LAVIS)
- [技术文档（Hugging Face BLIP）](https://huggingface.co/docs/transformers/model_doc/blip)
- [官方模型卡](https://huggingface.co/Salesforce/blip-image-captioning-base)

## 学习仓库与补充资料

- [LAVIS 仓库中的预训练与示例](https://github.com/salesforce/LAVIS)
- [BLIP 官方 README 的训练/推理说明](https://github.com/salesforce/BLIP)

## 读完要能回答

1. BLIP 的 ITC、ITM、LM 三个训练目标分别是什么？
2. 编码器-解码器结构如何同时服务检索和生成？
3. CapFilt 中的 Captioner 和 Filter 各做什么？
4. BLIP 与 CLIP 的目标函数和模型结构差异是什么？
5. 为什么数据清洗对多模态预训练重要？

## RTX 5090 实践任务

加载 BLIP 做 image captioning 和 VQA；拿 20-50 张图观察 caption 质量。再手工走一遍 CapFilt 思路：先生成候选 caption，再按图像-文本一致性筛掉明显错误的描述。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：CLIP](../05-clip/README.md) · [下一站：BLIP-2 →](../07-blip-2/README.md)
