# 合成 POPE 风格对象幻觉评测：yes/no 探测、校准与拒答

> 先读本文件，再看 [core.py](core.py) 的逐行中文注释，最后运行 [run.py](run.py)。
> 本课不是复刻真实 VLM，而是把 **POPE 的 yes/no 对象幻觉探测**、负采样、校准、拒答和提示扰动压缩成一个可在 CPU 上秒级运行的小实验。

## 1. 一句话理解

把“图像里有没有这个物体”变成二分类：给模型一张合成“图像”和一个物体查询，模型输出 yes/no；再用 random / popular / adversarial 三种负问题观察幻觉，用 ECE、温度缩放、置信度门限和提示偏置观察可靠性与稳健性。

## 2. 方法是什么

原始论文 *Evaluating Object Hallucination in Large Vision-Language Models* 提出 **POPE**（Polling-based Object Probing Evaluation）。它不再让模型自由生成图片描述，而是对每张图反复询问：

```text
Is there a <object> in the image?
```

模型只回答 Yes 或 No。真实存在于图中的物体构成正问题；图中不存在的物体构成负问题，负物体用三种策略采样：

- **Random**：从不在图中的物体里随机抽。
- **Popular**：优先抽训练语料/常见分布中频率高但不在图中的物体。
- **Adversarial**：优先抽与图中已有物体共现关系强、但当前不在图中的物体。

本实现用一个合成世界模拟这一过程：每个“图像”是一个 12 维的物体存在向量，另有一个带噪的 12 维“视觉证据”向量；一个小 MLP 接收“图像证据 + 物体 one-hot”，输出 yes/no 两个 logit。

## 3. 为什么这样设计

### 3.1 为什么用 yes/no 探测

自由生成评测有两类不稳定来源：一是**指令敏感**，同义的两条 caption 指令可能让幻觉指标翻倍、甚至改变模型排名；二是**解析敏感**，要从自由文本里抽取物体并做匹配，容易受到生成风格影响。POPE 把任务收窄成二分类，只需要判断 Yes/No，评分更稳定，也更容易推广到不同模型和未标注数据。

### 3.2 为什么要三种负采样

- Random 测的是“基本的视觉接地”；
- Popular 测的是模型对**常见物体的语言先验**依赖；
- Adversarial 测的是模型对**共现先验**依赖：看到桌子就更容易说“杯子”也在。

三者难度不同，因此不能只看一个混合后的总分；论文也反复强调用不同采样设置来暴露不同类型的幻觉。

### 3.3 为什么还要校准与拒答

高准确率不等于“知道自己什么时候可能答错”。用户真正需要的是：

- 概率可信（校准）：说 0.8 的置信度时，大约 80% 是对的；
- 不确定时能拒答：把可能答错的样本交给人或转人工。

温度缩放和选择性回答（selective prediction）是评估和部署 VLM 时可解释、低成本的两块机制；它们与 POPE 的 yes/no 设定天然兼容。

## 4. 数据流与张量形状

设物体数 $K=12$，训练图 $N_{\text{train}}=1200$，评估图 $N_{\text{eval}}=400$，每个 set 的问题数为 $M=1582$。令：

- `presence`：$(N,K)$ 的布尔矩阵，表示每个物体是否真的在图中；
- `evidence`：$(N,K)$ 的浮点矩阵，模拟弱视觉编码器给出的带噪证据；
- 查询字典 `image`：$(M,)$，`object`：$(M,)$，`label`：$(M,)$；
- `features`：$(M,2K)$，前 $K$ 维是 `evidence[image]`，后 $K$ 维是查询物体的 one-hot；
- `logits`：$(M,2)$，第 0 列是 no，第 1 列是 yes；`prob_yes = softmax(logits)[:,1]`，形状 $(M,)$。

```text
presence (N,K) ── sample_evidence ──► evidence (N,K)
                                             │
question: (image_i, object_j)                │
        │ build_features                     │
        ▼                                    ▼
features (M,2K) = [evidence[image_i] ; one_hot(object_j)]
        │ TinyYesNoClassifier: 2K → 64 → 32 → 2
        ▼
logits (M,2) ── softmax ──► prob_yes (M,) ──► metrics / ECE / refusal
        │
        └── 训练时与 label (M,) 算 cross_entropy
```

训练/评估切分：

- 训练：1200 张图，每图 2 个 positive + 2 个 random negative，共 4,733 条（部分图可用的正/负物体不足 2 个，所以小于 4,800）。
- 评估：400 张图，每图 2 个 positive + 每种策略 2 个 negative，共 1,582 条/策略；前 200 张图用于校准（fit temperature），后 200 张图用于测试，测试集每个 set 792 条。
- 每种负采样策略共享同一批 positive 问题，这样比较差异时只改变负样本构造，而不是同时改变正样本。

## 5. 核心函数

### 5.1 `sample_presence(generator, n_images, scene_priors)`

- **是什么**：采样合成图像的物体出现矩阵 $(N,K)$。
- **为什么**：要离线、可控地制造物体共现和流行度差异。
- **怎么做**：每张图先抽一个场景，再按该场景中每个物体的概率做 Bernoulli 抽样；空图补入概率最高的物体。

### 5.2 `sample_evidence(presence, generator, ...)`

- **是什么**：把真实存在关系变成带噪“视觉证据” $(N,K)$。
- **为什么**：真实视觉编码器会认错物体；证据太完美就没有幻觉可评估。
- **怎么做**：有物体的位置用较高均值，没有的位置用较低均值，再加高斯噪声并裁剪到 $[0,1]$。

### 5.3 `sample_positive_queries(...)` / `sample_negative_queries(...)`

- **是什么**：生成正/负问题。
- **为什么**：POPE 的核心是把“物体集合”变成 yes/no 查询。
- **怎么做**：正问题从 `presence` 为真的位置随机选；负问题从为假的位置按 random / popular / adversarial 三种策略选。Popular 按训练集频率排序；Adversarial 用训练集估计的条件共现 $P(b\mid a)$ 排序。

### 5.4 `build_features(evidence, queries)`

- **是什么**：拼接分类器输入。
- **为什么**：小模型必须同时看到“图里有什么”和“问的是哪个物体”。
- **怎么做**：`evidence[queries["image"]]` 给出 $(M,K)$，`one_hot(queries["object"])` 给出 $(M,K)$，沿最后一维拼接。

### 5.5 `TinyYesNoClassifier`

- **是什么**：极小 MLP（24→64→32→2，共 3,746 参数）。
- **为什么**：替代真实 VLM 的 yes/no 判别头，让实验可在 CPU 秒级运行。
- **怎么做**：`nn.Sequential` 堆三层线性层和 ReLU；输入 `(M,2K)`，输出 `(M,2)` logits。

### 5.6 `binary_metrics` / `expected_calibration_error` / `fit_temperature` / `selective_metrics`

- **是什么**：幻觉分类、校准与拒答指标。
- **为什么**：单看 accuracy 会掩盖 yes 偏差和过度自信。
- **怎么做**：
  - `binary_metrics` 用 0.5 阈值得到 TP/FP/FN/TN，报告 accuracy、precision、recall、F1、yes_rate 与 hallucination_rate。
  - `expected_calibration_error` 把置信度 $\max(p,1-p)$ 分 10 箱，计算 $\sum_m |B_m|/N \cdot |\mathrm{Acc}(B_m)-\mathrm{Conf}(B_m)|$。
  - `fit_temperature` 在校准集上网格搜索使 NLL 最小的 $T$。
  - `selective_metrics` 在 $\max(p,1-p)<\tau$ 时拒答，返回 refusal_rate、coverage 与 selective_accuracy。

## 6. 实验设置与真实结果

- 数据：合成数据；不下载任何文件。
- 设备：CPU；seed = 2023。
- 模型：3,746 参数；Adam lr = 1e-2；全批量 400 步。
- 训练 loss：从 `0.6931` 降到 `0.2184`。
- 完整输出见 [results.md](results.md)，关键测试指标（后 200 张图，n=792）如下：

| 负采样策略 | Accuracy | Precision | Recall | F1 | Hallucination rate | Yes rate |
|---|---:|---:|---:|---:|---:|---:|
| random | 0.8194 | 0.8285 | 0.8010 | 0.8145 | 0.1625 | 0.4785 |
| popular | 0.7803 | 0.7659 | 0.8010 | 0.7830 | 0.2400 | 0.5177 |
| adversarial | 0.7740 | 0.7566 | 0.8010 | 0.7782 | 0.2525 | 0.5240 |

- 校准：在独立校准 split 上拟合得到 `T=2.100`；测试集 ECE 从 `0.0754` 降到 `0.0519`。
- 拒答（random 测试集）：$\tau=0.8$ 时拒答率 `0.2159`、覆盖率 `0.7841`、选择性准确率 `0.8921`；$\tau=0.9$ 时分别为 `0.3308`、`0.6692`、`0.9170`。
- 提示偏置（给 yes logit 加 $\Delta$）：$\Delta=+2.0$ 时 yes rate 从 `0.4785` 升到 `0.6098`，幻觉率从 `0.1625` 升到 `0.3000`，而 accuracy 只从 `0.8194` 降到 `0.8119`。

**如何解释**：popular/adversarial 的幻觉率明显高于 random，说明模型部分利用了物体频率与共现先验；温度缩放只改变置信度，不改变预测；拒答以覆盖率换准确率；诱导性提示会推高 yes 比例和幻觉率，而这些变化会被 accuracy 掩盖。这里的数字都是 toy 机制实验，不能当作论文结果。

## 7. 与原论文/完整实现的差异

| 项目 | 原论文 POPE | 本实现 |
|---|---|---|
| 图像 | 真实 MSCOCO 等图像 | 合成的物体出现矩阵，不是像素 |
| 模型 | mPLUG-Owl、LLaVA、MultiModal-GPT、MiniGPT-4、InstructBLIP 等 LVLM | 3,746 参数的小 MLP |
| 探测对象 | 真实物体标注或 SEEM 自动分割结果 | 12 个合成物体 |
| 负采样 | random / popular / adversarial，基于真实标注与语料统计 | 三种策略的合成版本 |
| 指标 | accuracy、precision、recall、F1、yes 比例等 | 同左，另加 ECE、温度缩放、拒答与提示偏置 |
| 训练 | POPE 本身是评测协议，不训练模型 | 为机制验证训练一个小分类器 |
| 规模 | 真实图像与多个 LVLM | CPU 秒级、完全离线 |

## 8. 读后自测

1. 为什么 CHAIR 一类的自由生成指标会受指令影响？POPE 为什么更稳定？代价是什么？
2. random / popular / adversarial 分别构造什么负样本？为什么 popular 与 adversarial 更难？
3. 一个模型 accuracy 约为 50%，但 yes 比例为 100%，说明了什么？应该补看哪些指标？
4. 给出 TP=60、FP=20、FN=10、TN=110，计算 accuracy、precision、recall、F1、yes rate 与 hallucination rate。
5. ECE 的公式是什么？为什么温度缩放能降低 ECE 却不能提高 accuracy？
6. 拒答门限 $\tau$ 提高时，coverage 与 selective accuracy 通常怎样变化？为什么只报告 selective accuracy 会误导？
7. 为什么给 yes logit 加正偏置时，准确率可能几乎不变，但幻觉率明显上升？
8. 在真实 VLM 上复跑 POPE 时，需要控制哪些变量？（提示：图像集、prompt 模板、解析规则、负采样、yes 先验、数据污染）
9. POPE 式的对象幻觉评测能覆盖红队/越狱、偏见、隐私与可解释性吗？分别还缺哪些评测？

## 9. 运行命令

```bash
.venv\Scripts\python.exe courses\required\05-data-eval-align-safety\25-safety-reliability\impl\run.py
```

运行结束后会在终端打印 `device`、`seed`、参数量、loss、三种策略的指标、ECE/温度、拒答和提示扰动结果。
