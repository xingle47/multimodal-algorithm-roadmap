# Idefics2 fusion 消融运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniIdefics2(fusion, d_model=64, n_heads=4)`
- 训练：8 epochs，batch=64，AdamW lr=2e-3
- 配置：cross/concat × freeze_vision True/False

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\20-what-matters-vlm\impl\run.py
```

## 实际输出（关键结果）

```text
RESULT fusion=cross freeze=True total=40,394 trainable=37,258 test_acc=0.3203 elapsed=16.09s
RESULT fusion=cross freeze=False total=40,394 trainable=40,394 test_acc=0.2949 elapsed=0.93s
RESULT fusion=concat freeze=True total=40,266 trainable=37,130 test_acc=0.3066 elapsed=1.08s
RESULT fusion=concat freeze=False total=40,266 trainable=40,266 test_acc=0.3027 elapsed=0.91s
```

每个配置都训练了 8 epochs；`cross freeze=True` 的最终 test_acc 最高。
