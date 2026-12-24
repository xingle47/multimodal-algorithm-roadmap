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
- [原始论文详解](paper/README.md)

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：OS-Atlas: A Foundation Action Model for Generalist GUI Agents
- 作者：Zhiyong Wu 等（OS-Copilot / 上海 AI Lab）
- 发表：ICLR 2025（2024）
- arXiv：<https://arxiv.org/abs/2410.23218>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only gui-agent --papers`）

### 1. 研究背景与问题

GUI Agent 的输入是屏幕截图和自然语言指令，输出是点击、输入、滚动等动作。与普通 VQA 不同，GUI Agent 的输出必须落到可交互元素上（按钮、输入框、菜单项），并且要在多步操作中维护历史、观察反馈、恢复错误。GUI grounding 是其中的关键子问题：给定截图和指令，预测目标元素的坐标或元素 ID。此前的 GUI Agent 多依赖闭源模型或特定平台的 DOM/无障碍树；开源模型在跨平台 grounding 上表现有限，主要原因是缺少大规模、多样化的 GUI 数据。OS-Atlas 要回答的是：能否构建一个开源的 GUI 基础动作模型，通过大规模跨平台数据训练，在 grounding 和 agent 任务上取得强性能？论文的核心工作是：设计 GUI 数据采集流水线，从多个平台收集约 1300 万个 GUI 元素，训练 OS-Atlas-Base 做 grounding，再微调 OS-Atlas 做 agent 动作预测。论文还关心：数据多样性、平台覆盖、grounding 能力对 agent 任务的影响，以及如何评测单步 grounding 和多步任务。

### 2. 核心贡献

- 提出 OS-Atlas 数据采集流水线：从 Windows、Linux、macOS、Android 和 Web 等平台收集约 1300 万个 GUI 元素，构建大规模跨平台 GUI 数据集。
- 训练 OS-Atlas-Base：一个 GUI grounding 基础模型，能够根据截图和指令定位目标元素。
- 训练 OS-Atlas：在 OS-Atlas-Base 基础上微调，支持 GUI agent 的动作预测和多步任务。
- 在 ScreenSpot、ScreenSpot-v2 等 grounding 基准和 Mind2Web、AITW 等 agent 基准上评测，展示跨平台泛化能力。
- 分析数据规模、平台多样性、模型规模和训练策略对 grounding 与 agent 任务的影响。

### 3. 方法与结构

OS-Atlas 的输入是屏幕截图 $I$ 和自然语言指令 $l$，输出是目标元素的坐标或动作。Grounding 任务可以写成：给定 $I,l$，预测目标元素的边界框或点击点 $(x,y)$。论文把坐标归一化到 $[0,1]$，用语言模型生成坐标 token 或回归头预测。设屏幕宽高为 $W,H$，像素坐标 $(x,y)$ 归一化为：

$$
\hat{x} = \frac{x}{W}, \qquad \hat{y} = \frac{y}{H}
$$

评价 grounding 时，常用点击命中率：预测点 $\hat{p}$ 落在目标框 $B$ 内即算命中；框的重叠则用：

$$
\mathrm{IoU}(A,B) = \frac{|A\cap B|}{|A\cup B|}
$$

OS-Atlas 的骨干是 Qwen2-VL 系列视觉语言模型（论文使用 7B 规模），它把截图编码成视觉 token，与指令 token 拼接后送入 LLM，输出坐标或动作 token。数据采集流水线是论文的核心工程贡献：从开源平台和应用中提取 GUI 元素，利用无障碍树、DOM、截图和元素属性构造“截图—指令—元素”三元组；指令可以来自元素的功能描述、模板或模型生成。这样得到的 OS-Atlas-Base 数据覆盖多种平台和控件类型，模型学习到跨平台的 grounding 能力。训练分阶段：先在 OS-Atlas-Base 数据上训练 grounding，再在 agent 轨迹数据上微调，使模型能够输出点击、输入、滚动等动作。动作表示可以是坐标 token、元素 ID 或动作 token 序列；论文比较了不同的动作空间和输出格式。数据流上，截图经视觉编码器变成 token，指令经 tokenizer 变成文本 token，LLM 自回归生成坐标/动作 token，后处理把 token 解析成屏幕坐标或动作。与只在一个平台（如 Web）上训练的模型相比，OS-Atlas 强调跨平台数据多样性：不同操作系统的窗口、控件、分辨率和视觉风格差异很大，模型需要学会忽略平台特定的外观，关注控件的功能和语义。论文还讨论了 grounding 与 agent 任务的关系：grounding 是 agent 的基础能力，但 agent 还需要历史管理、错误恢复和长程规划。

### 4. 数据、训练与实验设置

OS-Atlas 的数据来自多个平台：Windows、Linux、macOS、Android 和 Web。论文通过自动化流水线收集约 1300 万个 GUI 元素，构造 grounding 训练数据；指令可以来自元素描述、模板或模型生成。训练分两阶段：第一阶段训练 OS-Atlas-Base，学习根据截图和指令定位元素；第二阶段在 agent 轨迹数据上微调，学习多步动作。模型骨干是 Qwen2-VL（7B），训练使用视觉语言模型的下一 token 预测损失；坐标被归一化并 token 化。评测分为 grounding 和 agent 两类：grounding 用 ScreenSpot、ScreenSpot-v2 等基准，指标是点击命中率（预测点是否落在目标框内）；agent 用 Mind2Web、AITW 等基准，指标是任务成功率或步骤成功率。基线包括：闭源 VLM（如 GPT-4V）、开源 GUI 模型（如 SeeClick）、以及平台特定的 agent。论文还做了消融：数据规模、平台覆盖、模型规模、训练阶段（是否先做 grounding 再微调 agent）、动作表示（坐标回归 vs token 生成）等。需要说明，OS-Atlas 的评测是单步 grounding 和多步 agent 任务的组合；单步 grounding 命中率高不等于多步任务成功率高，因为后者还涉及历史、规划和错误恢复。课程 `impl/` 中的 GroundingNet 用 $2\times2$ 合成界面复现坐标回归和网格分类，规模远小于 OS-Atlas，不能把 toy 的命中率当作论文指标。

### 5. 主要结果与证据

论文报告 OS-Atlas 在 ScreenSpot、ScreenSpot-v2 等 GUI grounding 基准上取得当时领先的结果，并在 Mind2Web、AITW 等 agent 基准上展示了跨平台泛化能力。具体来说，OS-Atlas-Base 通过大规模跨平台数据训练，能够定位不同操作系统和 Web 页面中的按钮、输入框、菜单项等元素；OS-Atlas 在 agent 任务上通过微调进一步提升了动作预测的成功率。消融实验显示：数据规模和平台多样性对 grounding 性能很重要；先训练 grounding 再微调 agent 比直接训练 agent 更有效；模型规模和数据质量也会影响结果；不同的动作表示（坐标 token、元素选择）各有优劣。论文还展示了定性例子：OS-Atlas 能够根据指令点击正确的控件、在跨平台界面中迁移，并在多步任务中执行点击、输入、滚动等动作。失败案例包括：需要长程规划、需要理解复杂应用状态、界面元素过小或遮挡、以及训练数据未覆盖的平台/应用。总体证据链是“跨平台数据采集—OS-Atlas-Base grounding—OS-Atlas agent 微调—grounding 与 agent 基准评测—消融分析”，支撑了论文的核心主张。需要强调，GUI agent 的最终评价是多步任务成功率，而不是单步 grounding 命中率；论文同时报告两类指标，读者应区分。

### 6. 局限与影响

OS-Atlas 的局限包括：第一，数据采集依赖无障碍树、DOM 和自动化工具，部分应用（如游戏、远程桌面、自绘界面）难以获取元素标注；第二，自动生成的指令和元素描述可能有噪声，影响训练质量；第三，跨平台泛化仍受限于训练数据覆盖，遇到新平台、新应用或新分辨率时可能失效；第四，GUI agent 的长程任务需要历史管理、错误恢复和规划，OS-Atlas 主要解决 grounding 和动作预测，长程能力仍有限；第五，安全与合规问题：GUI agent 可能误操作、越权或受到屏幕内容注入攻击，实际部署需要沙箱、权限控制和人工确认。影响方面，OS-Atlas 是开源 GUI 基础模型的代表性工作，推动了跨平台 GUI 数据采集和 grounding 模型的发展；后续工作（如 UGround、UI-TARS 等）在数据规模、模型架构和 agent 能力上继续改进。它也提醒工程实践：GUI agent 的评测要区分单步 grounding 和多步任务，不能只看点击命中率；真实部署要考虑分辨率缩放、DPI、窗口变化和可访问性树缺失。课程中把 OS-Atlas 与 SeeClick、Mind2Web、WebArena、OSWorld 放在一起，是为了让读者理解 GUI grounding 与长程操作的关系。

### 7. 阅读路线与思考题

建议先读摘要和引言，理解 GUI grounding 与普通 VQA 的区别；再读数据采集流水线和 OS-Atlas-Base/OS-Atlas 的训练流程；然后看 ScreenSpot、Mind2Web、AITW 的评测设置，最后对照消融实验。阅读时把 OS-Atlas 与 SeeClick、Mind2Web、WebArena、OSWorld 对照：SeeClick 做 GUI grounding，Mind2Web 做 Web agent 评测，WebArena/OSWorld 提供多步任务环境。思考题：GUI grounding 的输出空间与 VQA 有什么不同？为什么点击评测常用 point-in-bbox 而不是 IoU？跨平台数据为什么能提升泛化？自动采集的 GUI 数据可能有哪些噪声？单步 grounding 命中率与多步任务成功率之间是什么关系？GUI agent 的安全风险如何控制？把这些问题与课程 `impl/` 中的 `normalize_point`、`point_in_bbox`、`GroundingNet`、`point_to_grid_label` 和 `click_metrics` 对应起来，观察坐标归一化、网格分类和连续回归的差异。扩展阅读见课程 README 的“扩展论文”和“官方资源”。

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

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：39 · 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy](../39-embodied-vla/README.md) · [下一站：41 · 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票 →](../../06-reasoning/41-multimodal-reasoning/README.md)
