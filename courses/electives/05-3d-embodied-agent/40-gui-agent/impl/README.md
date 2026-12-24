# GUI Agent：屏幕理解、GUI Grounding 与长程操作 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`40`
- 阶段/性质：E · 3D、具身与 Agent（选修） / elective
- 先修：15 · LLaVA、21 · 多模态评测：指标、分层、异常样本与置信区间
- 主论文：**OS-Atlas: A Foundation Action Model for Generalist GUI Agents**（2024）

## 1. 一句话目标

GUI Agent 是 VLM 的高价值应用：输入截图和自然语言指令，输出点击/输入/滚动等动作。核心不是“会聊天”，而是把像素定位到可操作元素、处理多步历史和错误恢复；同时它和 OCR、文档理解、评测和安全高度相关。

## 2. 这节的机制实验做什么

实现屏幕坐标归一化与反归一化、bbox IoC/IoU 指标和动作 token 序列化；用 PIL 画一个带按钮/输入框/图标的合成 UI，训练一个小 grounding 头预测「点击目标」的坐标，比较网格分类 vs 连续回归，报告点击命中率。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `normalize_point`：把 (...,2) 的像素坐标除以宽高，得到归一化坐标。
- `denormalize_point`：把归一化坐标乘回宽高，得到像素坐标。
- `normalize_box`：把 xyxy 像素框除以宽高，得到 [0,1] 框。
- `denormalize_box`：把 [0,1] xyxy 框乘回宽高，得到像素框。
- `bbox_area`：box 形状 (...,4)，格式 xyxy，返回面积。
- `bbox_intersection`：两个 xyxy 框的交集面积，支持批量广播。
- `bbox_iou`：IoU = 交集 / 并集。
- `bbox_ioc`：IoC = 交集 / min(area_a, area_b)，衡量小框被覆盖的比例。
- `point_in_bbox`：points (...,2) 与 boxes (...,4) 逐元素判断；边界算命中。
- `serialize_click`：把像素点击点归一化后离散到 num_bins 网格，输出 3 个动作 token。
- `parse_click_tokens`：把 x/y token 解离散成 bin 中心并反归一化回像素坐标。
- `render_ui_pil`：按控件记录画按钮/输入框/图标，返回 (3,S,S) 浮点图像。
- `render_ui_torch`：无 PIL 时用像素掩码画控件，返回 (3,S,S) 浮点图像。
- `render_ui`：PIL 可用时用 PIL，否则回退到 torch。
- `sample_ui_elements`：在 2x2 网格上放置 4 个颜色互不相同的控件，返回带像素框的列表。
- `make_gui_dataset`：每张图含 4 个颜色各异的控件，指令是目标颜色的 one-hot，标签是目标中心与目标框。
- `GroundingNet`：见代码中的行注释
- `point_to_grid_label`：把 (N,2) 归一化点击坐标量化成 grid*grid 类别。
- `grid_to_point`：取 argmax 网格并用格中心作为点击坐标。
- `predict_points`：连续头直接输出，网格头解码为格中心。
- `click_metrics`：计算 point-in-bbox 命中率以及预测点到目标中心的像素误差。
- `total_params`：返回可训练参数总数。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\05-3d-embodied-agent\40-gui-agent\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. GUI grounding 与普通 visual grounding/VQA 的输出空间有什么区别？
2. 绝对坐标、归一化坐标、选择网格/元素集合各有什么优缺点？
3. 为什么 GUI 任务需要观察、动作、历史状态和错误恢复的闭环？
4. 点击框评测用 IoU 还是“命中最小的可交互区域”？如何定义？
5. OCR/图标/无文本按钮/分辨率缩放分别带来什么错误？
6. GUI Agent 的安全风险（误删、越权、注入）如何控制？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
