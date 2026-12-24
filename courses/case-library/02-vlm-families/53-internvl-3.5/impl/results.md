# MiniCascadeRL Online Stage 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`PolicyNet(d_model=64)`，57,162 参数
- Stage 1：监督 warmup 6 epochs
- Stage 2：online RL 150 steps，group_size=4，entropy_coef=0.01，KL 系数 0.1

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\53-internvl-3.5\impl\run.py
```

## 实际输出

```text
device=cuda params=57,162
stage=1 supervised warmup
epoch=01 test_loss=1.8760 test_acc=0.3086
epoch=02 test_loss=1.7378 test_acc=0.3438
epoch=03 test_loss=1.7382 test_acc=0.3262
epoch=04 test_loss=1.6567 test_acc=0.4043
epoch=05 test_loss=1.6277 test_acc=0.3789
epoch=06 test_loss=1.7230 test_acc=0.3809
before_rl test_loss=1.7230 test_acc=0.3809
stage=2 online RL
step=025 reward=0.2812 kl=0.1575 test_acc=0.4102
step=050 reward=0.3047 kl=0.3002 test_acc=0.3789
step=075 reward=0.2656 kl=0.2536 test_acc=0.4043
step=100 reward=0.3047 kl=0.1730 test_acc=0.3926
step=125 reward=0.3594 kl=0.3000 test_acc=0.4004
step=150 reward=0.2578 kl=0.3284 test_acc=0.3887
after_rl test_loss=1.7459 test_acc=0.3887 elapsed=0.82s
```

## 验证了什么

- 小的图像策略网络可以完成监督 warmup。
- 在线阶段可以采样动作、计算奖励和组内 advantage。
- 在线 RL 之后 `test_acc` 从 0.3809 变为 0.3887，变化很小。
- KL 正则项和 entropy bonus 参与了反向传播。
