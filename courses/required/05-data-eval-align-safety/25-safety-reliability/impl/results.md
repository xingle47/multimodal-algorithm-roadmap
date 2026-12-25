# 合成 POPE 风格对象幻觉评测运行结果

## 运行环境

- 项目：`E:\proj\llm`
- Python：3.13.3
- PyTorch：`2.10.0+cu130`（本实验只用 CPU）
- 设备：CPU
- 随机种子：2023
- 数据：合成数据，不下载任何文件；12 个物体、4 类场景、1200 张训练图 + 400 张评估图
- 任务：POPE 风格 yes/no 物体存在性探测
- 模型：`TinyYesNoClassifier`，输入为（图像证据 12 维 + 查询物体 one-hot 12 维），MLP 结构为 24→64→32→2，参数量 3,746
- 配置：每图 2 个正问题 + 2 个随机负问题；Adam(lr=1e-2)；全批量 400 步；评估时分别使用 random / popular / adversarial 负采样

## 复现命令

```bash
.venv\Scripts\python.exe courses\required\05-data-eval-align-safety\25-safety-reliability\impl\run.py
```

## 实际输出

```text
device=cpu seed=2023
objects=12 images: train=1200 eval=400
train_queries=4733 eval_queries_per_setting=1582 params=3746
step=000 loss=0.6931
step=100 loss=0.2804
step=200 loss=0.2510
step=300 loss=0.2299
step=399 loss=0.2184
--- POPE-style test split (second half of eval images) ---
     random n=792 acc=0.8194 precision=0.8285 recall=0.8010 f1=0.8145 hallucination=0.1625 yes_rate=0.4785
    popular n=792 acc=0.7803 precision=0.7659 recall=0.8010 f1=0.7830 hallucination=0.2400 yes_rate=0.5177
adversarial n=792 acc=0.7740 precision=0.7566 recall=0.8010 f1=0.7782 hallucination=0.2525 yes_rate=0.5240
calibration: temperature=2.100 ece_before=0.0754 ece_after=0.0519
refusal tau=0.7 refusal_rate=0.1376 coverage=0.8624 selective_accuracy=0.8726
refusal tau=0.8 refusal_rate=0.2159 coverage=0.7841 selective_accuracy=0.8921
refusal tau=0.9 refusal_rate=0.3308 coverage=0.6692 selective_accuracy=0.9170
--- prompt perturbation: add bias to the yes logit (test split, random negatives) ---
bias=-1.0 acc=0.8169 hallucination=0.0775 yes_rate=0.3902 refusal=0.2399 selective_acc=0.8721
bias=+0.0 acc=0.8194 hallucination=0.1625 yes_rate=0.4785 refusal=0.2159 selective_acc=0.8921
bias=+1.0 acc=0.8157 hallucination=0.2400 yes_rate=0.5530 refusal=0.1894 selective_acc=0.8847
bias=+2.0 acc=0.8119 hallucination=0.3000 yes_rate=0.6098 refusal=0.1742 selective_acc=0.8471
elapsed_seconds=7.62
```

（同一台机器上不同负载下，`elapsed_seconds` 在约 1.8–7.6 秒之间波动；本表记录其中一次完整运行的输出。）

## 验证了什么

- 训练输入形状为 `(M, 2K) = (4733, 24)`，输出 logits 为 `(M, 2)`，训练 loss 从 `0.6931` 降到 `0.2184`，说明小分类器确实学到了“图像证据 + 物体查询”的匹配关系。
- 在测试 split 上，random 负采样的准确率为 `0.8194`、幻觉率为 `0.1625`；popular 与 adversarial 负采样的幻觉率分别升到 `0.2400` 与 `0.2525`。这与 POPE 的动机一致：只靠语言先验/共现先验更容易被“常见但不存在”的物体诱导出 yes。
- yes 比例在 random 上为 `0.4785`，接近 50/50；在 popular / adversarial 上分别升到 `0.5177` / `0.5240`。
- 温度缩放（在独立校准 split 上拟合得到 `T = 2.100`）把测试 split 的 ECE 从 `0.0754` 降到 `0.0519`，但没有改变 argmax 预测，因此准确率不变。
- 置信度门限拒答在 `tau = 0.8` 时拒答 `0.2159`、覆盖率 `0.7841`、已回答样本准确率 `0.8921`；门限提高到 `0.9` 时覆盖率降到 `0.6692`，选择性准确率升到 `0.9170`，展示了 coverage–accuracy 取舍。
- 仅给 yes logit 加偏置模拟“诱导性提示”：从 `bias = 0` 到 `bias = +2.0`，yes 比例从 `0.4785` 升到 `0.6098`、幻觉率从 `0.1625` 升到 `0.3000`，但整体准确率只从 `0.8194` 降到 `0.8119`。**准确率几乎不变并不代表模型行为没有变坏**，这正是同时报告 yes 比例、幻觉率与校准指标的原因。

## 结果如何解释

- **负采样策略是评测的一部分**：random 更容易；popular/adversarial 更接近模型的语言先验与共现先验，因此幻觉率更高。对论文和真实 VLM 也都不能把三种设置的分数混在一起比较。
- **ECE 与准确率不同**：温度缩放是后处理校准，只让置信度更接近实际正确率，不能纠正错误样本；ECE 下降不代表模型更“聪明”，只代表置信度更可用。
- **拒答是风险–覆盖率的权衡**：拒答率越高，已回答部分通常越准，但用户拿到答案的比例越低。只报告 selective accuracy 而不报告 coverage 会误导。
- **提示偏置会系统性推高 yes**：在本实验的平衡测试集上，准确率对偏置不敏感，因为假阳性增加与部分真阳性增加相互抵消；但幻觉率、yes 比例和校准都会明显恶化。这对应真实 VLM 中“同意倾向/诱导性提问”的风险。

## 复现边界与局限

1. 这里的“图像”是合成的物体出现矩阵和带噪视觉证据，**不是真实像素**；分类器是 3,746 参数的小 MLP，不是 VLM。因此指标只能验证机制，不能与 POPE 论文或任何真实模型的成绩比较。
2. 只在 12 个物体、4 个合成场景上训练和测试；负采样策略用训练集的频率/条件共现统计构造，prompt 扰动被简化成 yes logit 加偏置，未模拟真实模板、解析规则与语言模型生成。
3. 未实现真实的视觉编码器、指令微调、生成式评估、红队/越狱、偏见、隐私与许可检查；这些属于本课程的安全可靠性框架，以及 `real_practice` 中的真实实验。
