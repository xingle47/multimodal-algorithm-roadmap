# 28 · SigLIP

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**Sigmoid Loss for Language Image Pre-Training**

> **提示**：论文官方实现位于 JAX/Flax 的 big_vision；本课程本地代码使用高 star 的 PyTorch OpenCLIP 实现，便于和前面的 CLIP 直接对比。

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

## 机制实验（本地可跑）

在 CIFAR-10 图文对上实现 sigmoid pairwise loss 和 CLIP softmax loss，固定相同的小模型和 batch，比较两种 loss 的收敛、batch 敏感性和检索 R@1。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：CLIP](../05-clip/README.md) · [下一站：多模态融合：Cross-Attention、Co-Attention 与 Latent Bottleneck →](../multimodal-fusion/README.md)
