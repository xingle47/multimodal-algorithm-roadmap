# Show-o dual-head 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`ShowODualHead(text_vocab=23, image_vocab=64, d_model=64, n_heads=4, n_layers=2, max_len=80)`，83,543 参数
- 训练：8 epochs，batch=64，AdamW lr=2e-3，weight_decay=1e-4

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\01-generation\27-show-o\impl\run.py
```

## 实际输出

```text
device=cuda params=83,543 text_vocab=23 text_len=11 image_vocab=64
grad_check step=0 text_grad_norm=0.048573 image_grad_norm=0.097888
epoch=01 text_loss=1.8803 image_loss=3.0136 text_acc=0.8030 image_acc=0.2079
epoch=02 text_loss=0.5670 image_loss=2.6023 text_acc=0.8571 image_acc=0.3085
epoch=03 text_loss=0.3979 image_loss=2.3345 text_acc=0.8673 image_acc=0.3443
epoch=04 text_loss=0.3623 image_loss=2.1760 text_acc=0.8743 image_acc=0.3787
epoch=05 text_loss=0.3521 image_loss=2.0479 text_acc=0.8737 image_acc=0.4072
epoch=06 text_loss=0.3398 image_loss=1.9568 text_acc=0.8676 image_acc=0.4346
epoch=07 text_loss=0.3322 image_loss=1.8820 text_acc=0.8750 image_acc=0.4558
epoch=08 text_loss=0.3248 image_loss=1.8250 text_acc=0.8714 image_acc=0.4806
RESULT text_acc=0.8714 image_acc=0.4806 elapsed=18.05s
```

## 验证了什么

- 共享 `token_embedding` 在第一步收到文本 loss 梯度 `0.048573` 和图像 loss 梯度 `0.097888`，两条损失都能反传；
- 最终字符级文本 token 准确率 87.14%；
- 最终 checkerboard mask 上的图像 token 预测准确率 48.06%；
- 图像 token 是 4×4 patch 平均 RGB 的 6-bit 颜色码，不是真实 VQ token。
