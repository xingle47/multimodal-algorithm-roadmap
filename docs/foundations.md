# P0 基础诊断与补课清单

> 配套课程：[第 01 课 · 基础诊断（数学·PyTorch·评测）](../courses/required/01-basic-diagnostics/01-p0-diagnostic/README.md)  
> 学习路线：[learning-path.md](learning-path.md) ｜ 环境：[rtx5090-setup.md](rtx5090-setup.md)  
> 诊断脚本：`courses/required/01-basic-diagnostics/01-p0-diagnostic/impl/diagnostic.py`

P0 不是"再上一遍数学课"，而是**门禁**：确认你在开始 Transformer / VLM 之前，数学、PyTorch、评测和显存估算没有硬缺口。
规则只有一条：**5 个模块，任一模块低于 80% 就先补，补完 2 周后再测**；不要凭"大概会"跳过。

## 1. 先跑诊断

在仓库根目录运行：

```bash
# 交互答题（选择题 + 自动检查你写的 self_check.py）
.venv\Scripts\python.exe courses\required\01-basic-diagnostics\01-p0-diagnostic\impl\diagnostic.py

# 非交互：直接传 20 个按题号顺序的答案（逗号或空格分隔；下面只是格式示例，不是答案）
.venv\Scripts\python.exe courses\required\01-basic-diagnostics\01-p0-diagnostic\impl\diagnostic.py --answers "B,A,C,B,A, ..."

# 只看题目 / 只检查代码题
.venv\Scripts\python.exe courses\required\01-basic-diagnostics\01-p0-diagnostic\impl\diagnostic.py --show
.venv\Scripts\python.exe courses\required\01-basic-diagnostics\01-p0-diagnostic\impl\diagnostic.py --code
```

脚本包含：

| 模块 | 题数 | 形式 | 通过线 |
|---|---:|---|---:|
| 数学基础 | 5 | 选择题 | 4/5（80%） |
| PyTorch 训练 | 5 | 选择题 | 4/5（80%） |
| 评测与统计 | 5 | 选择题 | 4/5（80%） |
| 形状与显存 | 5 | 选择题 | 4/5（80%） |
| 代码手写 | 5 | 自动测试 `impl/self_check.py` | 4/5（80%） |

选择题答错后脚本会打印解释；**先自己答，不要先看解释**。代码题必须自己写，不要 `import core.py`。

### 代码手写题（写在 `courses/required/01-basic-diagnostics/01-p0-diagnostic/impl/self_check.py`）

按下面的函数名和签名实现（可以看 `core.py` 找思路，但请独立写）：

```python
import torch

def softmax(x):
    """x: [N, C] logits；返回同一形状的概率，沿最后一维归一化。"""

def cross_entropy(logits, labels):
    """logits: [N, C]，labels: [N] 的 long；返回 batch 平均交叉熵（标量）。"""

def linear_forward_backward(x, weight, bias, labels):
    """logits = x @ weight.T + bias；weight: [C, D]，bias: [C]；
    返回 (loss, grad_weight, grad_bias)，分类型交叉熵 + 平均，梯度用闭式公式或 autograd 均可。
    """

def train_logistic(x, y, steps=200, lr=0.1, seed=0):
    """y 为 0/1 标签；用 torch.optim.Adam + BCEWithLogitsLoss 训练二分类逻辑回归
    （weight: [1, D]，bias: [1]）；固定 seed，返回 (weight, bias, final_loss)。
    """

def bootstrap_ci(sample, n_boot=1000, seed=0):
    """对 sample 的均值做有放回 bootstrap，返回 95% percentile 置信区间 (low, high)；
    也可返回 (low, high, mean)。
    """
```

通过代码题的最低要求：`softmax` 与 `torch.softmax` 一致；`cross_entropy` 与 `F.cross_entropy` 一致；
`linear_forward_backward` 的 loss 和两个梯度与 autograd 一致；`train_logistic` 能把一个简单可分的二分类问题
训练到 loss < 0.35；`bootstrap_ci` 能包含样本均值、同 seed 可复现、样本越多区间越窄。

## 2. 模块检查清单与补课

### 2.1 数学基础

**你应该能独立做到：**

- 写出矩阵乘法、广播、reshape、transpose 的形状；清楚 `(B,H,T,d)` 的 attention 张量每一步变成什么形状；
- 手推 softmax + 交叉熵对 logits 的梯度：**`(p - y) / N`**；
- 解释交叉熵、KL、负对数似然的关系（one-hot 标签时 `CE = KL`，因为 `H(p)=0`）；
- 用链式法则写反向传播；分得清矩阵求导里 Jacobian 的形状；
- 解释线性层的参数量 `in * out + out`，以及为什么 bias 是 `[out]`。

**补课顺序（约 3-5 天，每天 1-2 小时）：**

1. 3Blue1Brown 线性代数 + 微积分系列：[线性代数](https://www.3blue1brown.com/topics/linear-algebra)、[微积分](https://www.3blue1brown.com/topics/calculus)
2. Deep Learning Book 第 2 章（线性代数）和第 4 章（数值计算/梯度）的直觉部分：[deeplearningbook.org](https://www.deeplearningbook.org/)
3. Karpathy `micrograd` 手推链式法则和反向传播：[github.com/karpathy/micrograd](https://github.com/karpathy/micrograd)
4. 把 [P0 机制实验](../courses/required/01-basic-diagnostics/01-p0-diagnostic/impl/README.md) 里的 `softmax_ce_grad`、`linear_forward_backward` 手写一遍，再用 `torch.autograd.gradcheck` 验证。

**过关标志：** 能在纸上 5 分钟内推完 softmax + 交叉熵梯度，并说清每一步形状。

### 2.2 PyTorch 训练

**你应该能独立做到：**

- 写完整训练循环：`zero_grad → forward → loss → backward → step`，知道每步在做什么；
- 区分训练 / 验证：`model.train()` / `model.eval()`、`torch.no_grad()`、保存和恢复 `state_dict`；
- 解释 `detach()`、`retain_graph`、梯度累积（`loss / K` 再 backward，每 K 步 step 一次）；
- 解释 Adam 的 `m`（一阶矩/梯度均值估计）和 `v`（二阶矩/梯度平方均值估计）、bias correction；
- 解释 AdamW 与 Adam + L2 的关键区别：**weight decay 解耦，不进梯度/动量**；
- 知道学习率过大/过小、初始化、混合精度、梯度裁剪分别会造成什么症状。

**补课顺序（约 3-5 天）：**

1. PyTorch 官方教程 [Autograd](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) 和 [Optimization](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html)
2. Karpathy [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)：第 2 集手写反向传播、第 3 集整训练循环、第 4 集 MLP
3. [P0 机制实验](../courses/required/01-basic-diagnostics/01-p0-diagnostic/impl/README.md) 的 `fit_logistic` / `evaluate_logistic`，刻意制造一次学习率过大导致 loss 震荡（参考结果里的 `lr_1000`）
4. 读 [第 05 课 · 优化器与学习率](../courses/required/02-llm-basics/05-llm-training-optimizers/README.md) 的优化器对照，但先不要求全懂

**过关标志：** 不查资料写出训练循环，并能口头解释 `zero_grad/backward/step` 的顺序与 `eval()` 的必要性。

### 2.3 评测与统计

**你应该能独立做到：**

- 说清 train / val / test 的用途，以及为什么测试集反复调参会造成泄漏、指标偏乐观；
- 计算 bootstrap 95% 置信区间：**对评测样本有放回重采样**，不是对模型参数重采样；
- 区分宏平均（每类等权，适合类别不平衡）与微平均（按样本加权）；
- 解释 95% 置信区间的频率学含义，不把它说成"真值有 95% 概率落在区间内"；
- 知道多模态评测为什么要固定 prompt/分辨率、做 circular eval（选项循环移位）、分桶报告；
- 会报告"小提升"的显著性，不只看小数点后一位。

**补课顺序（约 2-3 天）：**

1. [多模态评测](../courses/required/05-data-eval-align-safety/23-multimodal-evaluation/README.md) 的 `practice` 和评测指标部分
2. [P0 机制实验](../courses/required/01-basic-diagnostics/01-p0-diagnostic/impl/README.md) 的 `bootstrap_ci` / `bootstrap_coverage`
3. 用 20 条样本手算 bootstrap：自己写几行 numpy 模拟，确认区间宽度随 `n` 增大而变窄
4. 读 [benchmarks.md](benchmarks.md) 的评测基准列表，选一个看它的指标定义

**过关标志：** 能解释"为什么 0.1% 的提升不能下结论"，并现场写出 bootstrap 伪代码。

### 2.4 形状与显存

**你应该能独立做到：**

- 写出 attention 的每一步形状：`Q [B,H,T,d]`、`K^T [B,H,d,T]`、分数 `[B,H,T,T]`、输出 `[B,H,T,d]`；
- 算参数量：embedding `V*d`、每层 attention `4d^2`、FFN（SwiGLU 是 3 个矩阵）；
- 算权重显存：参数量 × 字节数（BF16 = 2 字节）→ **7B ≈ 14 GB**；
- 写 KV cache 公式：`2 × n_layers × n_kv_heads × head_dim × batch × seq × dtype_bytes`；
- 解释 MQA/GQA 减少的是 KV head 数（不是 query head），能节省 cache 和带宽；
- 知道 decode 阶段（batch=1）主要受 **memory bandwidth** 限制（读权重和 KV cache），不是 FLOPs；
- 知道 FlashAttention 是**数学等价**的 IO/显存优化，不是近似；
- 估算激活显存、梯度检查点、梯度累积分别省什么。

**补课顺序（约 2-3 天）：**

1. [RTX 5090 本地环境](rtx5090-setup.md) 的显存规划部分
2. [第 07 课 · 推理效率](../courses/required/02-llm-basics/07-llm-inference-efficiency/README.md) 的 KV cache / GQA / FlashAttention 部分
3. [P0 机制实验](../courses/required/01-basic-diagnostics/01-p0-diagnostic/impl/README.md) 的 `bf16_weight_gb` / `kv_cache_bytes`，自己手算 7B 在 4k 和 8k 的 KV cache（结果应约 2 GiB / 4 GiB）
4. 0.5B-1B 小模型的真实 LoRA 微调可以放到后面的真实任务，不占 P0 时间

**过关标志：** 给出模型配置就能估算参数、权重显存和 KV cache，并指出哪个量随 batch / seq 线性增长。

### 2.5 代码手写

代码题就是上面的 `self_check.py`，每题都要独立写并跑测试：

| 函数 | 你要验证的事 | 对应知识点 |
|---|---|---|
| `softmax` | 与 `torch.softmax` 一致、每行和为 1 | 数值稳定、归一化 |
| `cross_entropy` | 与 `F.cross_entropy` 一致 | log-sum-exp、平均 |
| `linear_forward_backward` | loss/grad 与 autograd 一致 | 链式法则、形状 |
| `train_logistic` | 200 步 Adam 后 loss < 0.35 | 训练循环、优化器 |
| `bootstrap_ci` | 均值在区间内、同 seed 可复现、n 大区间窄 | 重采样、置信区间 |

**写不出来时：** 回到 `core.py` 看同名的 `softmax`、`cross_entropy`、`softmax_ce_grad`、`fit_logistic`、`bootstrap_ci`，
合上文件再写一遍，不要复制。

## 3. 补课顺序与时间表

按依赖顺序补，**不要同时开五个模块**：

| 周次 | 内容 | 产出 |
|---|---|---|
| 第 1 周前半 | 2.1 数学基础 → 手写 `softmax`、`cross_entropy`、`linear_forward_backward` | 3 个代码题通过；能推 CE 梯度 |
| 第 1 周后半 | 2.2 PyTorch 训练 → 手写 `train_logistic` | 完整训练循环；能解释 Adam/AdamW |
| 第 2 周前半 | 2.3 评测与统计 → 手写 `bootstrap_ci` | 能算 CI、识别泄漏 |
| 第 2 周后半 | 2.4 形状与显存 | 能手算参数、权重、KV cache；复跑诊断 |
| 复测 | `--answers` 重跑，目标全部模块 ≥ 80% | 进入 [第 03 课 · LLM 组件](../courses/required/02-llm-basics/03-llm-foundations/README.md) 或 [第 02 课 · Transformer](../courses/required/02-llm-basics/02-transformer/README.md) |

每天 1.5-2 小时，2 周足够；如果某模块第一次 < 40%，说明是缺前置知识，不要硬背选择题答案。

## 4. 建议资源

- [第 01 课 · 基础诊断课程](../courses/required/01-basic-diagnostics/01-p0-diagnostic/README.md)（主论文：The Matrix Calculus You Need For Deep Learning）
- [P0 机制实验 README](../courses/required/01-basic-diagnostics/01-p0-diagnostic/impl/README.md)
- [3Blue1Brown：线性代数](https://www.3blue1brown.com/topics/linear-algebra) / [微积分](https://www.3blue1brown.com/topics/calculus)
- [Deep Learning Book](https://www.deeplearningbook.org/)
- [Karpathy：nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero)、[micrograd](https://github.com/karpathy/micrograd)、[nanoGPT](https://github.com/karpathy/nanoGPT)
- [PyTorch 教程](https://docs.pytorch.org/tutorials/)
- 仓库内：[论文阅读方法](paper-reading.md)、[两个求职项目模板](projects.md)、[本地数据集与准备脚本](data.md)

## 5. 常见坑

- **只看视频不写代码**：诊断里的代码题必须自己敲，写不出来就是没过。
- **用测试集调参**：调完再报测试分数会虚高；超参只看验证集。
- **把 toy 实验当论文结果**：`impl/` 只是机制验证，不能写进简历当 SOTA。
- **显存只算权重**：忘了 KV cache / 激活 / 优化器状态；把公式写下来再估。
- **背选择题答案**：脚本的解释是为了帮你定位缺口；错题请回到对应小节补。
- **跳过评测统计直接读论文**：后面做 VLM 实验时，CI、分桶和泄漏会让你把噪声当提升。

## 6. 通过标准

1. 诊断脚本 5 个模块全部 ≥ 80%（即每个模块至少 4/5）；
2. 能合上资料回答：
   - softmax + 交叉熵梯度是什么，为什么是 `(p - y) / N`？
   - 训练循环的顺序是什么，`eval()` 和 `no_grad()` 各解决什么？
   - Adam 的 `m`、`v` 估计什么，AdamW 和 Adam + L2 差在哪？
   - bootstrap 置信区间在重采样什么，怎么读 95% 的含义？
   - attention 各步形状、7B BF16 权重显存、KV cache 公式是什么？
3. 代码题 5 个函数独立写并通过脚本测试；
4. 达到后直接进入 [第 03 课 · LLM 组件](../courses/required/02-llm-basics/03-llm-foundations/README.md)；如果还不会 attention 的 mask 和位置编码，先补 [第 02 课 · Transformer](../courses/required/02-llm-basics/02-transformer/README.md)。
