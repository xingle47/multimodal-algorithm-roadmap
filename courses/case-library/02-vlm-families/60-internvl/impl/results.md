# MiniInternVL 宽度缩放运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniInternVL(num_queries=8)`，分别 width=16、width=32
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，12 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\60-internvl\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
config width=16 d_model=64 params=75,210
width=16 epoch=01 train_loss=2.1994 test_loss=2.0704 test_acc=0.2168
width=16 epoch=02 train_loss=2.0319 test_loss=2.0728 test_acc=0.1914
width=16 epoch=03 train_loss=1.9097 test_loss=1.9115 test_acc=0.2852
width=16 epoch=04 train_loss=1.8229 test_loss=1.7117 test_acc=0.3438
width=16 epoch=05 train_loss=1.7272 test_loss=1.7613 test_acc=0.3516
width=16 epoch=06 train_loss=1.7088 test_loss=1.7468 test_acc=0.3535
width=16 epoch=07 train_loss=1.6570 test_loss=1.7037 test_acc=0.3691
width=16 epoch=08 train_loss=1.5724 test_loss=1.6964 test_acc=0.3320
width=16 epoch=09 train_loss=1.4890 test_loss=1.6745 test_acc=0.3887
width=16 epoch=10 train_loss=1.4226 test_loss=1.6021 test_acc=0.4121
width=16 epoch=11 train_loss=1.3905 test_loss=1.5893 test_acc=0.4238
width=16 epoch=12 train_loss=1.2798 test_loss=1.6593 test_acc=0.3828
final width=16 test_loss=1.6593 test_acc=0.3828 elapsed=17.19s
config width=32 d_model=128 params=294,794
width=32 epoch=01 train_loss=2.2575 test_loss=2.0360 test_acc=0.2168
width=32 epoch=02 train_loss=2.0173 test_loss=1.9732 test_acc=0.2461
width=32 epoch=03 train_loss=1.9321 test_loss=1.9685 test_acc=0.2832
width=32 epoch=04 train_loss=1.8570 test_loss=1.8886 test_acc=0.3086
width=32 epoch=05 train_loss=1.7927 test_loss=1.8724 test_acc=0.3066
width=32 epoch=06 train_loss=1.7630 test_loss=1.7821 test_acc=0.3340
width=32 epoch=07 train_loss=1.7483 test_loss=1.7532 test_acc=0.3262
width=32 epoch=08 train_loss=1.6804 test_loss=1.8021 test_acc=0.3086
width=32 epoch=09 train_loss=1.6187 test_loss=1.9493 test_acc=0.3086
width=32 epoch=10 train_loss=1.5690 test_loss=1.7069 test_acc=0.3750
width=32 epoch=11 train_loss=1.5398 test_loss=1.8627 test_acc=0.3301
width=32 epoch=12 train_loss=1.4143 test_loss=1.7578 test_acc=0.3672
final width=32 test_loss=1.7578 test_acc=0.3672 elapsed=1.79s
summary:
width=16 params=75,210 test_loss=1.6593 test_acc=0.3828 elapsed=17.19s
width=32 params=294,794 test_loss=1.7578 test_acc=0.3672 elapsed=1.79s
```

## 对比与解释

| width | 参数 | test_acc | test_loss |
|---:|---:|---:|---:|
| 16 | 75,210 | 0.3828 | 1.6593 |
| 32 | 294,794 | 0.3672 | 1.7578 |

- 宽度增加约 4 倍参数，但小数据上准确率下降；
- 这是典型的“模型容量增大但数据不足”的情况；
- 真实 InternVL 的 6B 视觉编码器依赖大规模预训练数据；
- 计时中 width=32 的 1.79s 是同一进程内第二次训练的复用了已初始化 CUDA 的状态，不能和第一次的 17.19s 直接比较。
