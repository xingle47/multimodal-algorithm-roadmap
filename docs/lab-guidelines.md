# 课程与机制实验规范

本仓库的课程按学习顺序编号为 **01–64**，目录结构为 `courses/<类型目录>/<NN>-<slug>/`：

- `courses/required/<子类>/<NN>-<slug>/`：必修（01–22）
- `courses/electives/<子类>/<NN>-<slug>/`：选修（23–41）
- `courses/case-library/<子类>/<NN>-<slug>/`：案例库（42–64）

编号与顺序由 [scripts/curriculum.py](../scripts/curriculum.py) 的 `STAGES` 决定，分类和路径由课程条目的 `group` 字段决定。改顺序时先改 `curriculum.py`，再重跑 `build_course.py`；不要手工移动课程目录或手改编号。

本仓库的 `impl/` 是**机制实验**，不是对论文大规模结果的复现。它的作用是：

1. 把论文核心公式落成可运行的 PyTorch；
2. 打印张量形状、loss、指标和最小实验；
3. 用 `real_practice` 明确真正的论文复现/作品集任务。

严禁把 toy 实验的指标写成论文 SOTA。

## 每门课程必须包含

```text
courses/<required|electives|case-library>/<类型目录>/<NN>-<slug>/
├── README.md       # 由 build_course.py 生成：知识点讲解、原始论文详解内嵌 + 实验 + 任务
├── lecture.md      # 知识点与原理讲解正文（源文件，会被内嵌进 README）
├── impl/
│   ├── README.md   # 机制实验说明：原理、数据流、形状、核心函数、实验、差异、自测
│   ├── core.py     # 最小 PyTorch 机制实现（每行中文行尾注释）
│   ├── run.py      # 可复跑实验；固定 seed；打印指标（每行中文行尾注释）
│   └── results.md  # 真实运行输出 + 解释（不能编造）
├── code/
│   ├── reference.py  # 离线 PyTorch 参考实现（可与 core.py 同源，但要标注）
│   └── SOURCES.md    # 上游代码/论文来源、许可、离线说明
└── paper/README.md   # 原始论文详细介绍（源文件，会被内嵌进 README 的“原始论文详解”）
```

课程 README、总览和 [PROGRESS.md](../PROGRESS.md) 由 `scripts/build_course.py` 生成；不要手改生成结果，改目录/编号/正文源文件后重新生成。

## 知识点讲解（lecture.md）

- 第一行是 `# <NN> · <topic> 知识点与原理讲解`；其中 `topic` 与课程 README 标题一致。
- 至少包含这些 H2 小节（可按课程微调标题）：
  1. 这课解决什么问题
  2. 前置知识
  3. 核心概念与公式
  4. 模型结构 / 算法流程与数据流
  5. 训练目标与推理流程
  6. 关键设计取舍与常见误区
  7. 与本课机制实验的对应
  8. 自测与论文阅读提示
- 面向有编程基础、数学/ML 需要边学边补的读者：符号先定义，张量形状写清楚，给出公式推导或直觉，不能只列名词。
- 不编造论文里的具体数值，不把 toy 指标写成论文 SOTA；引用数字以本课 README/`impl/results.md` 为准。
- 每篇正文至少 1200 个中文字符，建议 1500–2500；`lecture.md` 的内容会原样内嵌到课程 README 的“知识点与原理讲解”一节。
- 数学公式必须写成 Markdown LaTeX：行内用 `$...$`，独立公式用单独成行的 `$$` 块；不要用 `p_i = exp(z_i) / Σ_j exp(z_j)` 这类纯文本/Unicode 拼写。`scripts/check_repo.py` 会检查 `$` 定界符是否配对。

## 原始论文详解（paper/README.md）

- 第一行是 `# <主题> · 原始论文详解`，主题与课程 README 标题中的主题一致。
- 保留元数据列表：标题、作者、发表、arXiv、本地英文原文（或尚未下载状态）；不要改作者、年份、arXiv 编号和 PDF 状态。
- 必须包含以下 7 个 H2 小节，标题逐字一致：
  1. `## 1. 研究背景与问题`
  2. `## 2. 核心贡献`
  3. `## 3. 方法与结构`
  4. `## 4. 数据、训练与实验设置`
  5. `## 5. 主要结果与证据`
  6. `## 6. 局限与影响`
  7. `## 7. 阅读路线与思考题`
- 内容面向原始论文本身：背景与问题、核心贡献、方法与结构、数据和训练设置、主要结果与证据、局限与影响、阅读路线与思考题；每节要有实质内容，不能只列标题。
- 正文至少 1200 个中文字符（建议 1500–2600）；不要写成整门课的主题综述（除非论文本身就是综述/技术报告），不要写成课程实验报告，不要把本地 toy 指标写成论文结果；不要编造无法核实的精确数值。
- 数学公式用 LaTeX：行内 `$...$`，独立公式用单独成行的 `$$` 块。
- `paper/README.md` 会被内嵌到课程 README 的“原始论文详解”一节；`scripts/check_repo.py` 检查标题、7 个小节、中文长度和 `$` 配对。

## 代码要求

- 所有代码在 CPU 上可跑，GPU 可用时自动切换；单课运行尽量 < 60 秒。
- 固定随机种子，不依赖网络，不下载权重/数据。
- 只用已有数据：`data/tinyshakespeare.txt`、`data/cifar10_tiny.pt`；其他数据在 run.py 内用小规模合成数据生成（明确标注“合成”）。
- `impl/core.py` 与 `impl/run.py` 的**每个代码行**都要有中文行尾注释（字符串/文档字符串除外）。一行只写一个语句，便于加注释。
- 不要把大段逻辑塞进一行；shape、mask、loss、梯度流向要写清楚。
- `impl/run.py` 必须从仓库根目录运行：
  `.venv\Scripts\python.exe courses\<类型目录>\<NN>-<slug>\impl\run.py`
- 用 `sys.path`/同目录 import 引用 `core.py`；不要依赖 `scripts/` 里的可变配置。
- 如果实验较慢，缩小模型/步数并在 README 中明确说明，不要声称复现论文数字。

## 必跑的验证

1. `python courses/<类型目录>/<NN>-<slug>/impl/run.py` 实际跑通，保存输出。
2. `python -m py_compile courses/<类型目录>/<NN>-<slug>/impl/core.py courses/<类型目录>/<NN>-<slug>/impl/run.py`。
3. 检查每个代码行有注释（运行 `python scripts/check_repo.py`）。
4. 将真实输出写入 `impl/results.md`，包括设备、seed、参数量、指标和 1-2 个局限。
5. 运行 `python scripts/build_course.py` 重新生成 README（会自动把 `lecture.md` 和 `paper/README.md` 内嵌进去），并确认 `python scripts/check_repo.py` 通过。

## `impl/README.md` 最小结构

- 一句话理解
- 论文/方法是什么
- 为什么这样设计
- 数据流与张量形状
- 核心函数（是什么/为什么/怎么做）
- 实验设置与真实结果
- 与原论文/完整实现的差异（必须诚实）
- 自测问题（至少 5 个）
- 运行命令

## 真实任务不是可选项

每门课 README 的“真实任务（作品集）”给了真实模型/数据/评测方向。`impl/` 跑通只算完成机制部分；
`real_practice` 才是能写进简历的实验。不要把自己的机制实验指标冒充真实模型性能。
