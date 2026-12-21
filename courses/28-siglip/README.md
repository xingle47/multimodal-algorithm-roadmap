# 28 · SigLIP

> P2 · 架构与对齐　｜　原始论文：**Sigmoid Loss for Language Image Pre-Training**

> **提示**：论文官方实现位于 JAX/Flax 的 big_vision；本课程本地代码使用高 star 的 PyTorch OpenCLIP 实现，便于和前面的 CLIP 直接对比。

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

SigLIP 把 CLIP 的 softmax/InfoNCE 换成逐对 sigmoid loss，避免全局归一化，使小 batch 训练和更稳定的图像-文本预训练成为可能。

## 原始论文

- **标题**：Sigmoid Loss for Language Image Pre-Training
- **作者**：Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer
- **发表**：ICCV 2023 (Oral)（2023）
- **arXiv**：[abs/2303.15343](https://arxiv.org/abs/2303.15343)
- **PDF**：[arxiv.org/pdf/2303.15343](https://arxiv.org/pdf/2303.15343)

## 官方资源

- [官方代码（big_vision，JAX/Flax）](https://github.com/google-research/big_vision)
- [技术文档（Hugging Face SigLIP）](https://huggingface.co/docs/transformers/model_doc/siglip)
- [官方模型（SigLIP base patch16-224）](https://huggingface.co/google/siglip-base-patch16-224)

## 学习仓库与补充资料

- [OpenCLIP（PyTorch 实现，支持 SigLIP）](https://github.com/mlfoundations/open_clip)
- [Transformer 文档：SigLIP](https://huggingface.co/docs/transformers/model_doc/siglip)

## 读完要能回答

1. 为什么 CLIP 的 softmax 对比损失会受到 batch size 影响？
2. sigmoid loss 的 bias 参数为什么存在？去掉会怎样？
3. 逐对二分类损失为什么能处理非对角负样本？
4. SigLIP 与 CLIP 的表示质量、训练稳定性和工程成本如何比较？
5. 什么情况下仍然应该选择 softmax/InfoNCE？

## RTX 5090 实践任务

在 CIFAR-10 图文对上实现 sigmoid pairwise loss 和 CLIP softmax loss，固定相同的小模型和 batch，比较两种 loss 的收敛、batch 敏感性和检索 R@1。

## 完成标准

- [ ] 能合上论文讲清：问题、核心方法、关键实验、局限性
- [ ] 至少跑通一个官方/学习仓库示例，保存环境、命令和日志
- [ ] 完成上面的 5090 实践任务，记录质量、显存、延迟（如适用）
- [ ] 在 [notes.md](notes.md) 写下结论和 1 个仍未解决的问题

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Flamingo](../27-flamingo/README.md) · [下一站：ImageBind →](../29-imagebind/README.md)
