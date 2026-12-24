# 优化器、学习率与训练工程 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\02-llm-basics\05-llm-training-optimizers\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：26.08s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda seed=1234 steps=80 batch=32 block=32
params=73280 x=(32, 32) y=(32, 32) logits=(32, 32, 65) init_val=4.1905
optimizer comparison (lr: sgd=0.05, adam/adamw/adafactor=2e-3; state_mem 为理论优化器状态):
sgd-momentum   train=3.0863 val=3.0840 sec=0.89 state_mem=286.2KB
adam-l2        train=3.0069 val=2.9884 sec=1.09 state_mem=572.5KB
adamw          train=2.8389 val=2.8079 sec=0.94 state_mem=572.5KB
adafactor      train=2.6467 val=2.6102 sec=1.70 state_mem=12.9KB
adamw ablations (baseline = adamw wd=0.1 constant above):
no-weight-decay train=2.8300 val=2.8003 sec=0.97 state_mem=572.5KB
warmup+cosine  train=3.0601 val=3.0699 sec=0.90 state_mem=572.5KB
clip=1.0       train=2.7991 val=2.7726 sec=1.09 state_mem=572.5KB
amp-bf16       train=2.8407 val=2.8104 sec=1.17 state_mem=572.5KB
note: 所有结果来自 80 步 toy 训练，只用于机制对照，不代表论文结论。
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
