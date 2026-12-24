# V1 · 视频时序建模：Tubelet、时空 Attention、VideoMAE

> V · 视频（选修）　｜　选修　｜　主论文：**VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training**

> **提示**：先用合成运动视频验证时序结构，再上真实视频；不要只看单帧准确率。

## 先修

MM1 · 视觉自监督：对比学习与掩码建模、03 · ViT

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

视频不是“多帧图像分类”。时间因果、运动、长短期依赖、采样 FPS 和 token 数都决定模型能不能看懂“发生了什么”。VideoMAE 的 tube masking 也是理解视频自监督和高压缩率预训练的入口。

## 原始论文

- **标题**：VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training
- **作者**：Zhan Tong, Yibing Song, Jue Wang, Limin Wang
- **发表**：NeurIPS 2022（2022）
- **arXiv**：[abs/2203.12602](https://arxiv.org/abs/2203.12602)
- **PDF**：[arxiv.org/pdf/2203.12602](https://arxiv.org/pdf/2203.12602)

## 扩展论文

- [Is Space-Time Attention All You Need for Video Understanding? (2102.05095)](https://arxiv.org/abs/2102.05095)
- [ViViT: A Video Vision Transformer (2103.15691)](https://arxiv.org/abs/2103.15691)
- [Video Swin Transformer (2106.13230)](https://arxiv.org/abs/2106.13230)
- [SlowFast Networks for Video Recognition (1812.03982)](https://arxiv.org/abs/1812.03982)
- [VideoMAE V2: Scaling Video Masked Autoencoders with Dual Masking (2303.16727)](https://arxiv.org/abs/2303.16727)

## 官方资源

- [VideoMAE 官方仓库](https://github.com/MCG-NJU/VideoMAE)
- [Hugging Face VideoMAE 文档](https://huggingface.co/docs/transformers/model_doc/videomae)

## 学习仓库与补充资料

- [TimeSformer 官方仓库](https://github.com/facebookresearch/TimeSformer)
- [PyTorchVideo](https://github.com/facebookresearch/pytorchvideo)
- [Hugging Face Video Classification 教程](https://huggingface.co/docs/transformers/tasks/video_classification)

## 读完要能回答

1. 3D patch/tubelet 相比逐帧 2D patch 多了什么时间信息？
2. joint space-time attention、divided space-time attention、factorized attention 的成本有什么不同？
3. 视频 MAE 为什么需要 tube masking？随机帧和时空块 mask 有什么区别？
4. 帧采样率/帧数和时间感受野如何权衡？
5. SlowFast 的双路径分别关注什么？
6. 视频分类/检测/时序定位的指标和误差分析有什么不同？

## 机制实验（本地可跑）

实现 tubelet embedding、帧/时间位置编码、时空 attention 和 mask reconstruction loss；用合成的“移动小方块/方向/速度”视频，对比帧平均、时间卷积、joint attention、divided attention 四种时序聚合对动作分类的影响，并做 mask ratio 消融。

## 真实任务（作品集）

用 VideoMAE-small 在 UCF101 的小子集或自己的短片段上线性 probe/微调，比较 4/8/16 帧采样和不同分辨率；报告 top-1、显存、每秒处理帧数，并分析慢动作/遮挡/镜头切换失败。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：Qwen2.5-Omni](../39-qwen2.5-omni/README.md) · [下一站：长视频理解：视觉 token 压缩、时间定位与长上下文 →](../long-video-understanding/README.md)
