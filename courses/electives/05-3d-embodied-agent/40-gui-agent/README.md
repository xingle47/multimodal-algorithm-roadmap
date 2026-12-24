# 40 · GUI Agent：屏幕理解、GUI Grounding 与长程操作

> E · 3D、具身与 Agent（选修）　｜　选修　｜　主论文：**OS-Atlas: A Foundation Action Model for Generalist GUI Agents**

> **提示**：GUI Agent 必须闭环评测；只在一个截图上预测坐标不算“会操作电脑”。本课程只做离线/沙箱实验。

## 先修

15 · LLaVA、21 · 多模态评测：指标、分层、异常样本与置信区间

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

GUI Agent 是 VLM 的高价值应用：输入截图和自然语言指令，输出点击/输入/滚动等动作。核心不是“会聊天”，而是把像素定位到可操作元素、处理多步历史和错误恢复；同时它和 OCR、文档理解、评测和安全高度相关。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

GUI Agent 的输入是屏幕截图和自然语言指令，输出是点击、输入、滚动等动作。它和普通 VQA 不同：输出空间是像素坐标/控件选择/动作序列，必须能落到可交互元素上；又因为任务是多步的，必须维护历史、观察反馈并恢复错误。本课聚焦 GUI grounding：如何定义坐标、预测坐标、评测命中，以及为什么“在一张截图上预测坐标”不等于“会操作电脑”。

## 2. 前置知识

- 目标检测/visual grounding：bbox、坐标回归、分类。
- 屏幕坐标与分辨率、DPI 缩放。
- IoU 与点落框命中；归一化坐标。
- VLM 输入预处理：resize/pad 会改变坐标。
- Agent 循环：$\text{observation}\to\text{action}\to\text{feedback}$；评测指标与安全。

## 3. 核心概念与公式

坐标：像素点 $(x,y)$ 归一化为 $(x/W,y/H)$；bbox xyxy 归一化时逐边除以宽高；反归一时再乘回。点击评测用 point-in-bbox 判断预测点是否落在目标框内（边界算命中）；连续误差用像素欧氏距离。框指标：$\mathrm{IoU}=\frac{|A\cap B|}{|A\cup B|}$，$\mathrm{IoC}=\frac{|A\cap B|}{\min(|A|,|B|)}$。当目标框很小而预测框偏大时，IoU 会低，IoC 更能反映“小目标是否被覆盖”。

输出空间：

- 绝对像素回归：直观，但对分辨率、窗口缩放敏感；
- 归一化坐标回归：跨分辨率可用，模型需学会归一化；
- 网格分类：把平面分成 $G\times G$，输出 $(G,G)$ 或 $G^2$ 类，最后取格中心；token 方便但分辨率受 $G$ 限制；
- 元素选择：从 UI 树/候选框里选一个，最稳定但依赖可访问性树或检测器；
- 动作 token 序列化：如 `<|click|>` `<|x_k|>` `<|y_k|>`，把坐标离散成词表 token。

## 4. 模型结构 / 算法流程与数据流

make_gui_dataset 在 $2\times2$ 布局上放 4 个颜色不同的控件，指令是目标颜色 one-hot，标签是目标框/中心（归一化）。GroundingNet：三层 $\text{stride}=2$ 卷积加 AdaptiveAvgPool2d(2) 得 128 维，拼接 $\text{instruction}(4)$ 后经 MLP，连续头 sigmoid 输出 $(B,2)$，网格头输出 $(B,G,G)$。point_to_grid_label 把归一化点量化为 $\text{row}\cdot G+\text{col}$；grid_to_point 取 argmax 的格中心。serialize_click 把 $(x/W,y/H)$ 乘 num_bins 取整，生成 click/x/y 三个 token；parse_click_tokens 取 bin 中心再反归一化。run.py 演示 IoU=0.3913、IoC=0.5625、point_in_bbox=True。

## 5. 训练目标与推理流程

连续头用 MSE 拟合归一化中心；网格头用交叉熵拟合 $G^2$ 类；2000 步、batch=64、Adam lr=2e-3。评测 click_metrics 返回 point-in-bbox 命中率和到目标中心的像素误差（mean/median）。本课结果：continuous hit_rate=0.996、mean_px=1.26；grid_4 为 0.406、grid_8 为 0.941、grid_16 为 0.262（mean_px 12.34）。注意网格更细反而更差，这与固定训练预算、类别数 $G^2$ 增大、每类样本变少有关，不是“分辨率越高越好”；真实系统还要处理输入缩放、图标、无文本按钮和跨应用泛化。

## 6. 关键设计取舍与常见误区

连续回归在清晰合成界面上很准，但对遮挡、分辨率变化和跨域可能不稳；网格分类把输出变 token，方便 VLM 生成，但网格量化误差和类别爆炸；元素选择最可靠却依赖 DOM/无障碍树，部分应用拿不到；动作 token 需要与真实词表、分辨率、坐标变换严格对齐。常见误区：把 grounding 当 VQA 只用文本准确率；用 IoU 代替点击命中（点击只需点落框内）；忽略 resize/pad/DPI 导致的坐标偏移；只做单步截图评测不测多步闭环；把“看懂了”当“会操作”；不考虑误删、越权、屏幕内容注入等安全风险。真实 Agent 要在沙箱/虚拟机中运行，限制权限、加确认与回滚，并记录每步状态。

## 7. 与本课机制实验的对应

core.py 提供 normalize_point/denormalize_point、normalize_box/denormalize_box、bbox_area/intersection、bbox_iou/bbox_ioc、point_in_bbox、serialize_click/parse_click_tokens、render_ui（PIL/torch 回退）、sample_ui_elements、make_gui_dataset、GroundingNet、point_to_grid_label/grid_to_point、predict_points、click_metrics。run.py 的 train_grounding 与四组配置对应 MSE vs CE、不同网格。可做消融：把图像 resize 到 $16\times16$ 再预测并反变换；加亮度/位置噪声；改网格 $G$；比较连续与网格；换 instruction 编码；记录命中率与像素误差，不只报 loss。

## 8. 自测与论文阅读提示

回答：GUI grounding 与普通 visual grounding/VQA 的输出空间差别；绝对/归一化/网格/元素选择的优缺点；为什么需要观察-动作-历史闭环；点击评测为何常用 point-in-bbox 而非 IoU；OCR/图标/无文本按钮/分辨率缩放带来什么错误；安全风险如何控制。阅读 OS-Atlas（arXiv:2410.23218）重点看动作空间、数据构造、grounding 与 agent 评测；配套读 SeeClick（2401.10935）、Mind2Web（2306.06070）、WebArena（2307.13854）、OSWorld（2404.07972）、UI-TARS（2501.12326）。区分单步 grounding 指标与多步任务成功率。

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

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：39 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy](../39-embodied-vla/README.md) · [下一站：41 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票 →](../../06-reasoning/41-multimodal-reasoning/README.md)
