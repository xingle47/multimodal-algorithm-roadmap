# 05 · CLIP

> P1 · 跨模态基础　｜　原始论文：**Learning Transferable Visual Models From Natural Language Supervision**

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

## RTX 5090 实践任务

用 OpenCLIP 在 CIFAR-10 或 CIFAR-100 图像上做 zero-shot 分类和图文检索；换几组 prompt 模板，记录 top-1 和 R@1，并挑出典型失败样例做误差分析。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Swin Transformer](../04-swin-transformer/README.md) · [下一站：BLIP →](../06-blip/README.md)
