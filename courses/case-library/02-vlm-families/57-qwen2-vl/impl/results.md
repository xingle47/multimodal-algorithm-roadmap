# MiniQwen2VL M-RoPE 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniQwen2VL(d_model=128, n_heads=2, n_layers=2)`，291,210 参数
- M-RoPE：`head_dim=64`，`sections=(16,24,24)`
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\57-qwen2-vl\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=291,210 mrope_sections=16,24,24
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.1608 test_loss=1.9741 test_acc=0.2832
epoch=02 train_loss=1.9514 test_loss=1.8635 test_acc=0.3340
epoch=03 train_loss=1.8752 test_loss=1.8710 test_acc=0.3379
epoch=04 train_loss=1.8187 test_loss=1.8598 test_acc=0.3203
epoch=05 train_loss=1.7477 test_loss=1.8129 test_acc=0.3223
epoch=06 train_loss=1.6888 test_loss=1.8286 test_acc=0.3418
epoch=07 train_loss=1.6623 test_loss=1.7901 test_acc=0.3457
epoch=08 train_loss=1.5529 test_loss=1.8985 test_acc=0.3105
epoch=09 train_loss=1.5304 test_loss=1.7732 test_acc=0.3594
epoch=10 train_loss=1.4986 test_loss=1.8509 test_acc=0.3477
epoch=11 train_loss=1.4165 test_loss=1.9044 test_acc=0.3359
epoch=12 train_loss=1.3414 test_loss=1.9327 test_acc=0.3516
epoch=13 train_loss=1.2801 test_loss=1.9462 test_acc=0.3770
epoch=14 train_loss=1.2400 test_loss=1.9470 test_acc=0.3809
epoch=15 train_loss=1.1911 test_loss=1.9527 test_acc=0.3418
final test_loss=1.9527 test_acc=0.3418 elapsed=19.29s
```

## 验证了什么

- 四个 8×8 patch 得到 16 个视觉 token。
- 每个 token 有 `(t=0, h, w)` 三轴位置。
- M-RoPE 把 64 维 head 拆成 16/24/24 三段旋转，注意力前向反向正常。
- 最终分类准确率 34.18%，最高单轮 38.09%。

## 调试记录

第一次运行在 `model.to(device)` 时失败：自定义方法名 `_apply` 覆盖了 `nn.Module._apply`。重命名为 `_apply_rotary` 后成功。该问题与 M-RoPE 数学无关，是 Python 方法名与 PyTorch 内部约定的冲突。
