# MiniCPM-V Resampler 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniCPMV(d_model=64)`，grid_size=2/4/8（query=4/16/64）
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，8 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\66-minicpm-v\impl\run.py
```

## 实际输出

```text
config grid_size=2 queries=4 params=25,290
queries=4 epoch=01 test_loss=1.9288 test_acc=0.2871
queries=4 epoch=02 test_loss=2.0007 test_acc=0.2734
queries=4 epoch=03 test_loss=1.8838 test_acc=0.2891
queries=4 epoch=04 test_loss=1.8241 test_acc=0.3008
queries=4 epoch=05 test_loss=1.7329 test_acc=0.3516
queries=4 epoch=06 test_loss=1.7323 test_acc=0.3555
queries=4 epoch=07 test_loss=1.7279 test_acc=0.3301
queries=4 epoch=08 test_loss=1.6991 test_acc=0.4023
final queries=4 test_loss=1.6991 test_acc=0.4023 elapsed=15.70s
config grid_size=4 queries=16 params=26,058
queries=16 epoch=01 test_loss=1.9586 test_acc=0.2676
queries=16 epoch=02 test_loss=1.8802 test_acc=0.3066
queries=16 epoch=03 test_loss=1.8541 test_acc=0.3184
queries=16 epoch=04 test_loss=1.8278 test_acc=0.3359
queries=16 epoch=05 test_loss=1.7793 test_acc=0.3398
queries=16 epoch=06 test_loss=1.7687 test_acc=0.3555
queries=16 epoch=07 test_loss=1.7272 test_acc=0.3652
queries=16 epoch=08 test_loss=1.7745 test_acc=0.3477
final queries=16 test_loss=1.7745 test_acc=0.3477 elapsed=0.79s
config grid_size=8 queries=64 params=29,130
queries=64 epoch=01 test_loss=1.9741 test_acc=0.2754
queries=64 epoch=02 test_loss=1.8966 test_acc=0.2734
queries=64 epoch=03 test_loss=1.8621 test_acc=0.3184
queries=64 epoch=04 test_loss=1.8230 test_acc=0.3242
queries=64 epoch=05 test_loss=1.8377 test_acc=0.3066
queries=64 epoch=06 test_loss=1.7466 test_acc=0.3359
queries=64 epoch=07 test_loss=1.7371 test_acc=0.3652
queries=64 epoch=08 test_loss=1.7761 test_acc=0.3379
final queries=64 test_loss=1.7761 test_acc=0.3379 elapsed=0.80s
summary:
queries=4 params=25,290 test_acc=0.4023
queries=16 params=26,058 test_acc=0.3477
queries=64 params=29,130 test_acc=0.3379
```

> 计时说明：同一进程内第一次训练承担 CUDA/内核初始化开销，因此 query=4 的 15.70s 与后续配置的约 0.8s 不能直接用于比较速度；准确率和参数量的对比不受影响。
