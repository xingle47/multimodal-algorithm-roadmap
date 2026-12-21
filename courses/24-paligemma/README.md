# 24 · PaliGemma

> P1 · VLM 家族（扩展阅读）　｜　原始论文：**PaliGemma: A versatile 3B VLM for transfer**

> **提示**：原清单里的 “PileGemma” 按公开资料应指 Google 的 PaliGemma；本目录统一使用 PaliGemma。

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

PaliGemma 用 SigLIP + Gemma-2B 构成 3B 级 VLM，强调 transfer 和多任务 token 设计，适合学习轻量 VLM 的微调配方。

## 原始论文

- **标题**：PaliGemma: A versatile 3B VLM for transfer
- **作者**：Lucas Beyer 等（Google DeepMind）
- **发表**：arXiv preprint / 技术报告（2024）
- **arXiv**：[abs/2407.07726](https://arxiv.org/abs/2407.07726)
- **PDF**：[arxiv.org/pdf/2407.07726](https://arxiv.org/pdf/2407.07726)

## 官方资源

- [官方代码（google-research/big_vision）](https://github.com/google-research/big_vision)
- [官方技术文档（PaliGemma）](https://ai.google.dev/gemma/docs/paligemma)
- [官方权重（PaliGemma-3B-PT-224）](https://huggingface.co/google/paligemma-3b-pt-224)

## 学习仓库与补充资料

- [Hugging Face 官方博客：PaliGemma](https://huggingface.co/blog/paligemma)
- [Big Vision 中的 PaliGemma README](https://github.com/google-research/big_vision/tree/main/big_vision/configs/proj/paligemma)

## 读完要能回答

1. SigLIP 相比 CLIP 的视觉-语言预训练目标有什么不同？
2. PaliGemma 的 3B 参数由哪些模块组成？
3. location/segmentation 专用 token 如何表示检测框和掩码？
4. 为什么特别强调 transfer 和 fine-tuning recipe？
5. PaliGemma 与 LLaVA-1.5 的结构、训练数据和部署成本有什么差别？

## RTX 5090 实践任务

用 transformers 加载 PaliGemma-3B-PT-224 做 caption/VQA；用 LoRA 在一个小型检测/定位或 OCR 任务上微调；对比 224 与 448 输入分辨率的效果与显存。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：DeepSeek-VL](../23-deepseek-vl/README.md) · [下一站：Seed1.5-VL →](../25-seed1.5-vl/README.md)
