# 05 · CLIP

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**Learning Transferable Visual Models From Natural Language Supervision**

## 先修

无

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

CLIP 确立了图像-文本对比学习范式，是零样本分类、跨模态检索和 VLM 视觉-语言对齐的基础。

## 原始论文

- **标题**：Learning Transferable Visual Models From Natural Language Supervision
- **作者**：Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever
- **发表**：ICML 2021（2021）
- **arXiv**：[abs/2103.00020](https://arxiv.org/abs/2103.00020)
- **PDF**：[arxiv.org/pdf/2103.00020](https://arxiv.org/pdf/2103.00020)

## 官方资源

- [官方代码（openai/CLIP）](https://github.com/openai/CLIP)
- [官方博客](https://openai.com/index/clip/)
- [技术文档（Hugging Face CLIP）](https://huggingface.co/docs/transformers/model_doc/clip)
- [官方模型卡（CLIP ViT-B/32）](https://huggingface.co/openai/clip-vit-base-patch32)

## 学习仓库与补充资料

- [OpenCLIP（可复现/可扩展实现）](https://github.com/mlfoundations/open_clip)

## 读完要能回答

1. CLIP 的对比学习目标是什么？为什么需要对称损失？
2. logit scale / temperature 起什么作用？
3. 零样本分类是如何通过 prompt 实现的？
4. 为什么 prompt 模板会显著影响 zero-shot 精度？
5. CLIP 的图文数据噪声带来了哪些局限？

## 机制实验（本地可跑）

用 OpenCLIP 在 CIFAR-10 或 CIFAR-100 图像上做 zero-shot 分类和图文检索；换几组 prompt 模板，记录 top-1 和 R@1，并挑出典型失败样例做误差分析。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：视觉自监督：对比学习与掩码建模](../self-supervised-vision/README.md) · [下一站：SigLIP →](../28-siglip/README.md)
