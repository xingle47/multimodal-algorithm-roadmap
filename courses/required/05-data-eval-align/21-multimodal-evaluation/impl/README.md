# 多模态评测：指标、分层、异常样本与置信区间 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`21`
- 阶段/性质：M3 · 数据、评测与对齐 / required
- 先修：15 · LLaVA
- 主论文：**MMBench: Is Your Multi-modal Model an All-around Player?**（2024）

## 1. 一句话目标

“我的模型更强”必须落在可复现的评测协议上。多模态评测比文本评测更容易受 prompt、分辨率、选项顺序、judge 偏差和数据泄漏影响；算法岗必须能自己设计小评测集、做分桶和统计显著性。

## 2. 这节的机制实验做什么

实现评测结果聚合器：读取 JSONL 预测，计算 per-category 准确率、宏平均、bootstrap 95% CI、拒答率和幻觉率；对同一份模型输出做 circular eval 和对不同 judge prompt 的敏感性分析。用含 20 条陷阱样本的本地小评测集演示“总分不变但分桶变差”。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `write_jsonl`：每条记录占一行，保证可被 load_jsonl 读回。
- `load_jsonl`：逐行解析 JSON，忽略空行。
- `format_pred_text`：模拟简洁字母、句子和带解释三种预测文本。
- `make_synthetic_records`：生成 300 条基础样本、40 条不可回答样本和 20 条陷阱样本。
- `make_circular_records`：模拟答案位置偏斜且模型偏爱首个选项的评测集。
- `answerable_records`：只保留 answerable=True 的记录。
- `accuracy`：在可回答记录上计算准确率，拒答按错误处理。
- `per_category_accuracy`：按 category 分层，没有样本的类别记为 0。
- `macro_average`：对各类别准确率取等权平均。
- `bootstrap_ci`：对可回答样本的有放回重采样，返回点估计与分位数区间。
- `refusal_stats`：返回全体拒答率与不可回答子集的拒答率。
- `hallucination_rate`：不可回答却没有拒答的比例，作为简化的幻觉率。
- `circular_eval`：返回原始选项顺序与循环旋转后的准确率。
- `judge_correct`：严格模式要求文本恰为字母，宽松模式抽取首个独立选项字母。
- `judge_accuracy`：在可回答记录上按指定 judge 模式计算准确率。
- `judge_disagreement`：严格与宽松 judge 给出不同判定的可回答样本比例。
- `trap_analysis`：比较移除/加入 20 条陷阱样本前后的总准确率、宏平均和分桶准确率。
- `torch_accuracy`：与 accuracy 相同口径：拒答算错；用于交叉校验张量聚合与纯 Python 聚合一致。

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\05-data-eval-align\21-multimodal-evaluation\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. 准确率、宏平均、选项循环评测（circular eval）分别解决什么问题？
2. 为什么需要用固定 prompt 模板和相同分辨率做公平比较？
3. LLM-as-a-judge 的偏差从哪里来？怎样校准和抽查？
4. 自助法 bootstrap 置信区间怎么计算？为什么不能只看 0.1% 的小数点提升？
5. 怎样按题型/分辨率/语言/图像类型分桶，发现总体分数掩盖的失败？
6. 数据泄漏、评测集污染和训练数据重叠怎样检测？
7. 多模态幻觉评测与一般问答准确率的区别是什么？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
