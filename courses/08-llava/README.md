# 08 · LLaVA

> P1 · VLM 入门　｜　原始论文：**Visual Instruction Tuning**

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

LLaVA 用 GPT-4 生成多模态指令数据，并用简单的线性投影把视觉编码器接到 LLM。它是理解开源 VLM 训练范式的起点。

## 原始论文

- **标题**：Visual Instruction Tuning
- **作者**：Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee
- **发表**：NeurIPS 2023 (Oral)（2023）
- **arXiv**：[abs/2304.08485](https://arxiv.org/abs/2304.08485)
- **PDF**：[arxiv.org/pdf/2304.08485](https://arxiv.org/pdf/2304.08485)

## 官方资源

- [官方代码（haotian-liu/LLaVA）](https://github.com/haotian-liu/LLaVA)
- [官方项目页](https://llava-vl.github.io/)
- [技术文档（Hugging Face LLaVA）](https://huggingface.co/docs/transformers/model_doc/llava)

## 学习仓库与补充资料

- [LLaVA 官方训练/评测脚本](https://github.com/haotian-liu/LLaVA)
- [LLaMA-Factory（VLM 微调框架）](https://github.com/hiyouga/LLaMA-Factory)

## 读完要能回答

1. LLaVA 的两阶段训练分别训练哪些参数、用什么数据？
2. 为什么简单的线性投影也能取得不错效果？
3. GPT-4 生成的多模态指令数据包含哪几类任务？
4. 视觉 token 是如何与文本 token 拼接的？
5. LLaVA 常见幻觉来自哪里？

## RTX 5090 实践任务

用 LLaVA-1.5-7B 的官方推理示例跑通对话；再用 LLaMA-Factory/QLoRA 在 100-300 条自定义图文指令上微调。对比微调前后的成功案例与失败案例。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：BLIP-2](../07-blip-2/README.md) · [下一站：LLaVA-1.5 →](../09-llava-1.5/README.md)
