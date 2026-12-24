# 多模态对齐与偏好优化：RLHF、DPO、GRPO · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`22`
- 阶段/性质：M3 · 数据、评测与对齐 / required
- 先修：21 · 多模态评测：指标、分层、异常样本与置信区间
- 主论文：**Direct Preference Optimization: Your Language Model is Secretly a Reward Model**（2023）

## 1. 一句话目标

SFT 只告诉模型“像什么答案”，对齐告诉模型“两个答案里哪个更好”。多模态模型要处理幻觉、拒答、格式、事实性和推理质量，偏好优化是把这些要求变成训练信号的核心方法。

## 2. 这节的机制实验做什么

从零实现 DPO loss、reward margin 和 reference logprob 计算；用一个小 LM 在合成的偏好对上训练若干步，检查 chosen/rejected margin、KL 和长度变化。再用 toy multimodal 数据构造“更忠实于图像”的偏好对，验证数据错误会怎样污染目标。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `build_vocab`：见代码中的行注释
- `encode_response`：见代码中的行注释
- `build_candidate_ids`：见代码中的行注释
- `ImageEncoder`：见代码中的行注释
- `TinyCaptionLM`：见代码中的行注释
- `dpo_objective`：见代码中的行注释
- `candidate_logprobs`：见代码中的行注释
- `evaluate_candidates`：见代码中的行注释
- `preference_stats`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\required\05-data-eval-align\22-multimodal-alignment\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. RLHF 的 reward model、PPO 和 KL 约束各在防止什么问题？
2. DPO 如何消掉显式 reward model？它的隐式 reward 和 reference model 是什么？
3. DPO 的 β、reference model 和 chosen/rejected 数据质量分别影响什么？
4. GRPO 为什么不用 value model？组内归一化在优化什么？
5. 多模态偏好数据里，视觉幻觉、格式和事实性如何标注？
6. 为什么 DPO 可能 reward hacking 或产生长度偏置？怎样监控？
7. SFT、DPO、RM+PPO、GRPO 的成本和适用场景有什么不同？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
