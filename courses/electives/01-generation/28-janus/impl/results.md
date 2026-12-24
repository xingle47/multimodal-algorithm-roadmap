# MiniJanus 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniJanus(d_model=64, n_heads=4, n_layers=2)`，133,357 参数
- 训练：8 epochs，batch=64，AdamW lr=2e-3，weight_decay=1e-4
- 目标：分类交叉熵 + 标准化图像的 MSE 重建

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\01-generation\28-janus\impl\run.py
```

## 实际输出

```text
device=cuda params=133,357
u_tokens=(2, 64, 64) g_tokens=(2, 64, 64) merged=(2, 128, 64) cls=(2, 10) recon=(2, 3, 32, 32)
grad_check step=0 shared_cls=0.101504 shared_recon=0.016581 understanding_enc=0.443567 generation_enc=0.341467
epoch=01 loss=2.5117 cls=2.1312 recon=0.3805 test_acc=0.2480 test_mse=0.1860
epoch=02 loss=2.1255 cls=1.9751 recon=0.1504 test_acc=0.2715 test_mse=0.1237
epoch=03 loss=1.9378 cls=1.8193 recon=0.1185 test_acc=0.3438 test_mse=0.1049
epoch=04 loss=1.8138 cls=1.7087 recon=0.1051 test_acc=0.4004 test_mse=0.0868
epoch=05 loss=1.6604 cls=1.5667 recon=0.0937 test_acc=0.3750 test_mse=0.0790
epoch=06 loss=1.5534 cls=1.4673 recon=0.0861 test_acc=0.4043 test_mse=0.0718
epoch=07 loss=1.4030 cls=1.3148 recon=0.0882 test_acc=0.4043 test_mse=0.0716
epoch=08 loss=1.2509 cls=1.1650 recon=0.0859 test_acc=0.3984 test_mse=0.0757
RESULT test_acc=0.3984 test_mse=0.0757 elapsed=2.24s
```

## 验证了什么

- 理解路径输出 `64` 个 token，生成路径输出 `64` 个 token，拼接后为 `128` 个 token；
- 分类输出 shape `(2,10)`，重建输出 shape `(2,3,32,32)`；
- 分类和重建 loss 对共享 Transformer 参数的梯度都非零；
- 两个 encoder 的梯度范数都非零，说明两条路径均参与训练；
- 最终分类准确率 39.84%，重建 MSE 0.0757。
