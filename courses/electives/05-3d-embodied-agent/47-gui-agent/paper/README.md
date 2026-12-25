# GUI Agent：屏幕理解、GUI Grounding 与长程操作 · 原始论文详解

- 标题：OS-Atlas: A Foundation Action Model for Generalist GUI Agents
- 作者：Zhiyong Wu 等（OS-Copilot / 上海 AI Lab）
- 发表：ICLR 2025（2024）
- arXiv：<https://arxiv.org/abs/2410.23218>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only gui-agent --papers`）

## 1. 研究背景与问题

GUI Agent 的输入是屏幕截图和自然语言指令，输出是点击、输入、滚动等动作。与普通 VQA 不同，GUI Agent 的输出必须落到可交互元素上（按钮、输入框、菜单项），并且要在多步操作中维护历史、观察反馈、恢复错误。GUI grounding 是其中的关键子问题：给定截图和指令，预测目标元素的坐标或元素 ID。此前的 GUI Agent 多依赖闭源模型或特定平台的 DOM/无障碍树；开源模型在跨平台 grounding 上表现有限，主要原因是缺少大规模、多样化的 GUI 数据。OS-Atlas 要回答的是：能否构建一个开源的 GUI 基础动作模型，通过大规模跨平台数据训练，在 grounding 和 agent 任务上取得强性能？论文的核心工作是：设计 GUI 数据采集流水线，从多个平台收集约 1300 万个 GUI 元素，训练 OS-Atlas-Base 做 grounding，再微调 OS-Atlas 做 agent 动作预测。论文还关心：数据多样性、平台覆盖、grounding 能力对 agent 任务的影响，以及如何评测单步 grounding 和多步任务。

## 2. 核心贡献

- 提出 OS-Atlas 数据采集流水线：从 Windows、Linux、macOS、Android 和 Web 等平台收集约 1300 万个 GUI 元素，构建大规模跨平台 GUI 数据集。
- 训练 OS-Atlas-Base：一个 GUI grounding 基础模型，能够根据截图和指令定位目标元素。
- 训练 OS-Atlas：在 OS-Atlas-Base 基础上微调，支持 GUI agent 的动作预测和多步任务。
- 在 ScreenSpot、ScreenSpot-v2 等 grounding 基准和 Mind2Web、AITW 等 agent 基准上评测，展示跨平台泛化能力。
- 分析数据规模、平台多样性、模型规模和训练策略对 grounding 与 agent 任务的影响。

## 3. 方法与结构

OS-Atlas 的输入是屏幕截图 $I$ 和自然语言指令 $l$，输出是目标元素的坐标或动作。Grounding 任务可以写成：给定 $I,l$，预测目标元素的边界框或点击点 $(x,y)$。论文把坐标归一化到 $[0,1]$，用语言模型生成坐标 token 或回归头预测。设屏幕宽高为 $W,H$，像素坐标 $(x,y)$ 归一化为：

$$
\hat{x} = \frac{x}{W}, \qquad \hat{y} = \frac{y}{H}
$$

评价 grounding 时，常用点击命中率：预测点 $\hat{p}$ 落在目标框 $B$ 内即算命中；框的重叠则用：

$$
\mathrm{IoU}(A,B) = \frac{|A\cap B|}{|A\cup B|}
$$

OS-Atlas 的骨干是 Qwen2-VL 系列视觉语言模型（论文使用 7B 规模），它把截图编码成视觉 token，与指令 token 拼接后送入 LLM，输出坐标或动作 token。数据采集流水线是论文的核心工程贡献：从开源平台和应用中提取 GUI 元素，利用无障碍树、DOM、截图和元素属性构造“截图—指令—元素”三元组；指令可以来自元素的功能描述、模板或模型生成。这样得到的 OS-Atlas-Base 数据覆盖多种平台和控件类型，模型学习到跨平台的 grounding 能力。训练分阶段：先在 OS-Atlas-Base 数据上训练 grounding，再在 agent 轨迹数据上微调，使模型能够输出点击、输入、滚动等动作。动作表示可以是坐标 token、元素 ID 或动作 token 序列；论文比较了不同的动作空间和输出格式。数据流上，截图经视觉编码器变成 token，指令经 tokenizer 变成文本 token，LLM 自回归生成坐标/动作 token，后处理把 token 解析成屏幕坐标或动作。与只在一个平台（如 Web）上训练的模型相比，OS-Atlas 强调跨平台数据多样性：不同操作系统的窗口、控件、分辨率和视觉风格差异很大，模型需要学会忽略平台特定的外观，关注控件的功能和语义。论文还讨论了 grounding 与 agent 任务的关系：grounding 是 agent 的基础能力，但 agent 还需要历史管理、错误恢复和长程规划。

## 4. 数据、训练与实验设置

OS-Atlas 的数据来自多个平台：Windows、Linux、macOS、Android 和 Web。论文通过自动化流水线收集约 1300 万个 GUI 元素，构造 grounding 训练数据；指令可以来自元素描述、模板或模型生成。训练分两阶段：第一阶段训练 OS-Atlas-Base，学习根据截图和指令定位元素；第二阶段在 agent 轨迹数据上微调，学习多步动作。模型骨干是 Qwen2-VL（7B），训练使用视觉语言模型的下一 token 预测损失；坐标被归一化并 token 化。评测分为 grounding 和 agent 两类：grounding 用 ScreenSpot、ScreenSpot-v2 等基准，指标是点击命中率（预测点是否落在目标框内）；agent 用 Mind2Web、AITW 等基准，指标是任务成功率或步骤成功率。基线包括：闭源 VLM（如 GPT-4V）、开源 GUI 模型（如 SeeClick）、以及平台特定的 agent。论文还做了消融：数据规模、平台覆盖、模型规模、训练阶段（是否先做 grounding 再微调 agent）、动作表示（坐标回归 vs token 生成）等。需要说明，OS-Atlas 的评测是单步 grounding 和多步 agent 任务的组合；单步 grounding 命中率高不等于多步任务成功率高，因为后者还涉及历史、规划和错误恢复。课程 `impl/` 中的 GroundingNet 用 $2\times2$ 合成界面复现坐标回归和网格分类，规模远小于 OS-Atlas，不能把 toy 的命中率当作论文指标。

## 5. 主要结果与证据

论文报告 OS-Atlas 在 ScreenSpot、ScreenSpot-v2 等 GUI grounding 基准上取得当时领先的结果，并在 Mind2Web、AITW 等 agent 基准上展示了跨平台泛化能力。具体来说，OS-Atlas-Base 通过大规模跨平台数据训练，能够定位不同操作系统和 Web 页面中的按钮、输入框、菜单项等元素；OS-Atlas 在 agent 任务上通过微调进一步提升了动作预测的成功率。消融实验显示：数据规模和平台多样性对 grounding 性能很重要；先训练 grounding 再微调 agent 比直接训练 agent 更有效；模型规模和数据质量也会影响结果；不同的动作表示（坐标 token、元素选择）各有优劣。论文还展示了定性例子：OS-Atlas 能够根据指令点击正确的控件、在跨平台界面中迁移，并在多步任务中执行点击、输入、滚动等动作。失败案例包括：需要长程规划、需要理解复杂应用状态、界面元素过小或遮挡、以及训练数据未覆盖的平台/应用。总体证据链是“跨平台数据采集—OS-Atlas-Base grounding—OS-Atlas agent 微调—grounding 与 agent 基准评测—消融分析”，支撑了论文的核心主张。需要强调，GUI agent 的最终评价是多步任务成功率，而不是单步 grounding 命中率；论文同时报告两类指标，读者应区分。

## 6. 局限与影响

OS-Atlas 的局限包括：第一，数据采集依赖无障碍树、DOM 和自动化工具，部分应用（如游戏、远程桌面、自绘界面）难以获取元素标注；第二，自动生成的指令和元素描述可能有噪声，影响训练质量；第三，跨平台泛化仍受限于训练数据覆盖，遇到新平台、新应用或新分辨率时可能失效；第四，GUI agent 的长程任务需要历史管理、错误恢复和规划，OS-Atlas 主要解决 grounding 和动作预测，长程能力仍有限；第五，安全与合规问题：GUI agent 可能误操作、越权或受到屏幕内容注入攻击，实际部署需要沙箱、权限控制和人工确认。影响方面，OS-Atlas 是开源 GUI 基础模型的代表性工作，推动了跨平台 GUI 数据采集和 grounding 模型的发展；后续工作（如 UGround、UI-TARS 等）在数据规模、模型架构和 agent 能力上继续改进。它也提醒工程实践：GUI agent 的评测要区分单步 grounding 和多步任务，不能只看点击命中率；真实部署要考虑分辨率缩放、DPI、窗口变化和可访问性树缺失。课程中把 OS-Atlas 与 SeeClick、Mind2Web、WebArena、OSWorld 放在一起，是为了让读者理解 GUI grounding 与长程操作的关系。

## 7. 阅读路线与思考题

建议先读摘要和引言，理解 GUI grounding 与普通 VQA 的区别；再读数据采集流水线和 OS-Atlas-Base/OS-Atlas 的训练流程；然后看 ScreenSpot、Mind2Web、AITW 的评测设置，最后对照消融实验。阅读时把 OS-Atlas 与 SeeClick、Mind2Web、WebArena、OSWorld 对照：SeeClick 做 GUI grounding，Mind2Web 做 Web agent 评测，WebArena/OSWorld 提供多步任务环境。思考题：GUI grounding 的输出空间与 VQA 有什么不同？为什么点击评测常用 point-in-bbox 而不是 IoU？跨平台数据为什么能提升泛化？自动采集的 GUI 数据可能有哪些噪声？单步 grounding 命中率与多步任务成功率之间是什么关系？GUI agent 的安全风险如何控制？把这些问题与课程 `impl/` 中的 `normalize_point`、`point_in_bbox`、`GroundingNet`、`point_to_grid_label` 和 `click_metrics` 对应起来，观察坐标归一化、网格分类和连续回归的差异。扩展阅读见课程 README 的“扩展论文”和“官方资源”。
