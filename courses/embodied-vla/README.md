# E2 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy

> E · 3D、具身与 Agent（选修）　｜　选修　｜　主论文：**OpenVLA: An Open-Source Vision-Language-Action Model**

> **提示**：5090 单卡适合做 OpenVLA/Octo 的 LoRA 和离线分析，不适合完整多机器人预训练。重点理解动作表示和评测闭环。

## 先修

08 · LLaVA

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

VLA 把 VLM 从“回答问题”推向“控制机器人”：输入图像+语言指令+本体状态，输出动作（连续或离散 token）。它需要同时处理感知、动作空间、数据采集、时序和闭环安全，是多模态算法里最接近物理世界的一支。

## 原始论文

- **标题**：OpenVLA: An Open-Source Vision-Language-Action Model
- **作者**：Moo Jin Kim 等（OpenVLA / Stanford 等）
- **发表**：CoRL 2024（2024）
- **arXiv**：[abs/2406.09246](https://arxiv.org/abs/2406.09246)
- **PDF**：[arxiv.org/pdf/2406.09246](https://arxiv.org/pdf/2406.09246)

## 扩展论文

- [RT-1: Robotics Transformer for Real-World Control at Scale (2212.06817)](https://arxiv.org/abs/2212.06817)
- [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control (2307.15818)](https://arxiv.org/abs/2307.15818)
- [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion (2303.04137)](https://arxiv.org/abs/2303.04137)
- [Octo: An Open-Source Generalist Robot Policy (2405.12213)](https://arxiv.org/abs/2405.12213)
- [π0: A Vision-Language-Action Flow Model for General Robot Control (2410.24164)](https://arxiv.org/abs/2410.24164)

## 官方资源

- [OpenVLA 官方仓库](https://github.com/openvla/openvla)
- [OpenVLA 项目页](https://openvla.github.io/)
- [Hugging Face OpenVLA 模型](https://huggingface.co/openvla/openvla-7b)

## 学习仓库与补充资料

- [RT-2 项目页](https://robotics-transformer2.github.io/)
- [Diffusion Policy 官方仓库](https://github.com/real-stanford/diffusion_policy)
- [Octo 项目](https://github.com/octo-models/octo)

## 读完要能回答

1. 动作空间是连续回归还是离散 token？离散化粒度如何影响精度？
2. RT-2 为什么把 VLM 的文本输出改成动作 token？
3. 动作 chunking 和 action horizon 如何影响闭环控制频率和误差累积？
4. Diffusion Policy 为什么用扩散/flow 来建模多模态动作分布？
5. 机器人数据的相机、本体状态、动作归一化和时间对齐有哪些坑？
6. 离线模仿学习的评测为什么不能只看动作 MSE？

## 机制实验（本地可跑）

实现一个最小 VLA 动作头：把 7 维连续动作归一化后离散成 token（或分位数 bin），用图像/文本特征预测动作 token；在合成的 2D 轨迹数据上比较连续 MSE、离散交叉熵和 action chunking 的误差。实现一个简单 Diffusion Policy 在 2D 轨迹上的训练/采样。

## 真实任务（作品集）

用 OpenVLA/Octo 加载一个开放 demo 数据集做离线评估（动作误差/成功率）；若有仿真环境，跑 20 次闭环任务，记录成功率、推理延迟、GPU 显存和失败类型。没有机器人时不要声称“学会了控制”。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM](../3d-vision/README.md) · [下一站：GUI Agent：屏幕理解、GUI Grounding 与长程操作 →](../gui-agent/README.md)
