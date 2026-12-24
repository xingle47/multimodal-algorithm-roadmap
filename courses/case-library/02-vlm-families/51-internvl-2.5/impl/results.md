# MiniMPO 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniMPO(d_model=64)`，66,176 参数
- 训练：500 steps，batch=32，AdamW lr=2e-3，beta=10.0

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\51-internvl-2.5\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=66,176 beta=10.0
step=0000 ranking_acc=0.0957
step=0050 loss=0.4347 ranking_acc=0.1641
step=0100 loss=0.4728 ranking_acc=0.2031
step=0150 loss=0.5325 ranking_acc=0.2480
step=0200 loss=0.4100 ranking_acc=0.2461
step=0250 loss=0.5039 ranking_acc=0.2832
step=0300 loss=0.3905 ranking_acc=0.2676
step=0350 loss=0.5797 ranking_acc=0.2793
step=0400 loss=0.4517 ranking_acc=0.3145
step=0450 loss=0.4328 ranking_acc=0.2422
step=0500 loss=0.6220 ranking_acc=0.3594
final ranking_acc=0.3594 elapsed=3.67s
```

## 验证了什么

- `mpo_loss` 使用 chosen/rejected 的分数差作为偏好目标。
- 10 类匹配准确率从 9.57% 提升到 35.94%，说明 preference objective 有效。
- 训练只需 500 steps、3.67 秒，便于做 beta、负样本类型的快速消融。
