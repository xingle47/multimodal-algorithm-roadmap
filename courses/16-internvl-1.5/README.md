# 16 · InternVL 1.5

> P1 · VLM 家族（扩展阅读）　｜　原始论文：**How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites**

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

这篇报告系统展示了开源模型如何缩小与 GPT-4V 的差距，动态高分辨率输入是其中最值得关注的工程点。

## 原始论文

- **标题**：How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites
- **作者**：Zhe Chen, Weiyun Wang 等（InternVL Team）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2404.16821](https://arxiv.org/abs/2404.16821)
- **PDF**：[arxiv.org/pdf/2404.16821](https://arxiv.org/pdf/2404.16821)

## 官方资源

- [官方代码（OpenGVLab/InternVL）](https://github.com/OpenGVLab/InternVL)
- [官方技术文档](https://internvl.readthedocs.io/en/latest/)
- [官方权重（InternVL-Chat-V1-5）](https://huggingface.co/OpenGVLab/InternVL-Chat-V1-5)

## 学习仓库与补充资料

- [InternVL 官方示例与推理脚本](https://github.com/OpenGVLab/InternVL)
- [InternVL 技术文档](https://internvl.readthedocs.io/en/latest/)

## 读完要能回答

1. 动态高分辨率输入如何把大图切成 tile？
2. 像素重排 / visual token 压缩如何影响质量与速度？
3. 为什么高质量 OCR 数据对 VLM 如此关键？
4. InternVL 1.5 与 GPT-4V 的差距体现在哪些评测？
5. 多图/视频输入如何组织？

## RTX 5090 实践任务

用 vLLM 或 transformers 部署 InternVL-Chat-V1-5，测试不同分辨率/tile 配置对 OCR 和图表问答的影响；记录视觉 token 数和显存。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：InternVL](../15-internvl/README.md) · [下一站：InternVL 2.5 →](../17-internvl-2.5/README.md)
