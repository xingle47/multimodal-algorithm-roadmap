# MiniInstructBLIP 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniInstructBLIP(d_model=64, n_heads=4, num_queries=8, num_layers=2)`，139,724 参数
- 任务：任务 0 为 10 类分类；任务 1 为 animal/vehicle 二分类
- 优化：AdamW，lr=2e-3，600 steps，每步交替任务

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\03-methods\73-instructblip\impl\run.py
```

## 实际输出

```text
device=cuda params=139,724 tasks=class10,animal_vehicle queries=8
step=100 task=0 loss=2.0728
step=200 task=0 loss=2.0711
step=300 task=0 loss=1.6876
step=400 task=0 loss=1.7470
step=500 task=0 loss=1.6120
step=600 task=0 loss=1.5597
final acc10=0.3633 acc_binary=0.8320 query_diff=0.037232 elapsed=20.32s
```

> 上面打印的都是 `task=0` 的 loss，因为打印点是 100、200……这些偶数步；训练本身每步在任务 0/1 之间交替，两个任务都参与了训练。

## 验证了什么

- 同一个图像在两条不同指令下产生的 query 存在差异：`query_diff=0.037232`。
- 10 类准确率 36.33%，animal/vehicle 二分类 83.20%。
- Q-Former 同时接收图像 token 和指令 token；指令 padding 被 mask。
- 双任务训练流程可以正常前向、反向和更新。
