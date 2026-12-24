# 08 · LLaVA

> M2 · VLM 架构与训练　｜　必修　｜　主论文：**Visual Instruction Tuning**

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

## 机制实验（本地可跑）

用 LLaVA-1.5-7B 的官方推理示例跑通对话；再用 LLaMA-Factory/QLoRA 在 100-300 条自定义图文指令上微调。对比微调前后的成功案例与失败案例。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Flamingo](../27-flamingo/README.md) · [下一站：LLaVA-1.5 →](../09-llava-1.5/README.md)
