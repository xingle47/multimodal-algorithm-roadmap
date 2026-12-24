# E3 · GUI Agent：屏幕理解、GUI Grounding 与长程操作

> E · 3D、具身与 Agent（选修）　｜　选修　｜　主论文：**OS-Atlas: A Foundation Action Model for Generalist GUI Agents**

> **提示**：GUI Agent 必须闭环评测；只在一个截图上预测坐标不算“会操作电脑”。本课程只做离线/沙箱实验。

## 先修

08 · LLaVA、MM4 · 多模态评测：指标、分层、异常样本与置信区间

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

GUI Agent 是 VLM 的高价值应用：输入截图和自然语言指令，输出点击/输入/滚动等动作。核心不是“会聊天”，而是把像素定位到可操作元素、处理多步历史和错误恢复；同时它和 OCR、文档理解、评测和安全高度相关。

## 原始论文

- **标题**：OS-Atlas: A Foundation Action Model for Generalist GUI Agents
- **作者**：Zhiyong Wu 等（OS-Copilot / 上海 AI Lab）
- **发表**：ICLR 2025（2024）
- **arXiv**：[abs/2410.23218](https://arxiv.org/abs/2410.23218)
- **PDF**：[arxiv.org/pdf/2410.23218](https://arxiv.org/pdf/2410.23218)

## 扩展论文

- [SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents (2401.10935)](https://arxiv.org/abs/2401.10935)
- [Mind2Web: Towards a Generalist Agent for the Web (2306.06070)](https://arxiv.org/abs/2306.06070)
- [WebArena: A Realistic Web Environment for Building Autonomous Agents (2307.13854)](https://arxiv.org/abs/2307.13854)
- [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments (2404.07972)](https://arxiv.org/abs/2404.07972)
- [UI-TARS: Pioneering Automated GUI Interaction with Native Agents (2501.12326)](https://arxiv.org/abs/2501.12326)

## 官方资源

- [OS-Atlas 官方仓库](https://github.com/OS-Copilot/OS-Atlas)
- [OS-Atlas 项目页](https://osatlas.github.io/)
- [OSWorld 官方仓库](https://github.com/xlang-ai/OSWorld)

## 学习仓库与补充资料

- [SeeClick 官方仓库](https://github.com/njucckevin/SeeClick)
- [Mind2Web](https://github.com/OSU-NLP-Group/Mind2Web)
- [WebArena](https://github.com/web-arena-x/webarena)
- [UI-TARS](https://github.com/bytedance/UI-TARS)

## 读完要能回答

1. GUI grounding 与普通 visual grounding/VQA 的输出空间有什么区别？
2. 绝对坐标、归一化坐标、选择网格/元素集合各有什么优缺点？
3. 为什么 GUI 任务需要观察、动作、历史状态和错误恢复的闭环？
4. 点击框评测用 IoU 还是“命中最小的可交互区域”？如何定义？
5. OCR/图标/无文本按钮/分辨率缩放分别带来什么错误？
6. GUI Agent 的安全风险（误删、越权、注入）如何控制？

## 机制实验（本地可跑）

实现屏幕坐标归一化与反归一化、bbox IoC/IoU 指标和动作 token 序列化；用 PIL 画一个带按钮/输入框/图标的合成 UI，训练一个小 grounding 头预测「点击目标」的坐标，比较网格分类 vs 连续回归，报告点击命中率。

## 真实任务（作品集）

用 OS-Atlas/UI-TARS 在一个小截图上做 grounding（50 个元素），统计 point-in-bbox 命中率、坐标误差和推理延迟；再跑 20 个 Mind2Web/OSWorld 风格任务，记录步数、成功率和失败类型。观察真实环境时务必在沙箱/虚拟机中运行。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy](../embodied-vla/README.md) · [下一站：多模态推理与测试时扩展：视觉搜索、CoT、自洽投票 →](../multimodal-reasoning/README.md)
