# 新课程机制实验规范

本仓库的 `impl/` 是**机制实验**，不是对论文大规模结果的复现。它的作用是：

1. 把论文核心公式落成可运行的 PyTorch；
2. 打印张量形状、loss、指标和最小实验；
3. 用 `real_practice` 明确真正的论文复现/作品集任务。

严禁把 toy 实验的指标写成论文 SOTA。

## 每门新课程必须包含

```text
courses/<slug>/
├── impl/
│   ├── README.md       # 原理、数据流、形状、核心函数、实验、差异、自测
│   ├── core.py         # 最小 PyTorch 机制实现
│   ├── run.py          # 可复跑实验；固定 seed；打印指标
│   └── results.md      # 真实运行输出 + 解释（不能编造）
├── code/
│   ├── reference.py    # 离线 PyTorch 参考实现（可与 core.py 同源，但要标注）
│   └── SOURCES.md      # 上游代码/论文来源、许可、离线说明
└── paper/README.md     # 已由生成脚本创建；不要清空
```

课程 README、notes 由 `scripts/build_course.py` 生成；除必要时补 notes/实验外，不要改。

## 代码要求

- 所有代码在 CPU 上可跑，GPU 可用时自动切换；单课运行尽量 < 60 秒。
- 固定随机种子，不依赖网络，不下载权重/数据。
- 只用已有数据：`data/tinyshakespeare.txt`、`data/cifar10_tiny.pt`；其他数据在 run.py 内用小规模合成数据生成（明确标注“合成”）。
- `impl/core.py` 与 `impl/run.py` 的**每个代码行**都要有中文行尾注释（字符串/文档字符串除外）。一行只写一个语句，便于加注释。
- 不要把大段逻辑塞进一行；shape、mask、loss、梯度流向要写清楚。
- `impl/run.py` 必须从仓库根目录运行：
  `.venv\Scripts\python.exe courses\<slug>\impl\run.py`
- 用 `sys.path`/同目录 import 引用 `core.py`；不要依赖 `scripts/` 里的可变配置。
- 如果实验较慢，缩小模型/步数并在 README 中明确说明，不要声称复现论文数字。

## 必跑的验证

1. `python courses/<slug>/impl/run.py` 实际跑通，保存输出。
2. `python -m py_compile courses/<slug>/impl/core.py courses/<slug>/impl/run.py`。
3. 检查每个代码行有注释（可参考仓库里的 `scripts/check_repo.py`）。
4. 将真实输出写入 `impl/results.md`，包括设备、seed、参数量、指标和 1-2 个局限。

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
