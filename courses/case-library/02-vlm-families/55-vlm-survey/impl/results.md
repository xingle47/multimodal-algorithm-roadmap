# EarlyFusionVLM 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`EarlyFusionVLM(d_model=64, n_heads=4, num_classes=10)`，44,618 参数
- 文本：字符级 prompt `"what is in this image?"`，vocab 13
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\55-vlm-survey\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=44,618 vocab_size=13 prompt='what is in this image?'
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.1137 test_loss=1.9129 test_acc=0.2812
epoch=02 train_loss=1.9597 test_loss=1.8795 test_acc=0.2734
epoch=03 train_loss=1.8919 test_loss=1.8677 test_acc=0.2656
epoch=04 train_loss=1.8543 test_loss=1.8175 test_acc=0.3125
epoch=05 train_loss=1.8044 test_loss=1.7302 test_acc=0.3457
epoch=06 train_loss=1.7387 test_loss=1.8011 test_acc=0.3223
epoch=07 train_loss=1.7194 test_loss=1.8332 test_acc=0.3281
epoch=08 train_loss=1.6968 test_loss=1.7360 test_acc=0.3418
epoch=09 train_loss=1.6651 test_loss=1.8469 test_acc=0.3262
epoch=10 train_loss=1.6290 test_loss=1.7265 test_acc=0.3398
epoch=11 train_loss=1.5734 test_loss=1.6854 test_acc=0.3691
epoch=12 train_loss=1.5518 test_loss=1.7106 test_acc=0.3574
epoch=13 train_loss=1.5424 test_loss=1.7332 test_acc=0.3340
epoch=14 train_loss=1.4766 test_loss=1.7052 test_acc=0.3613
epoch=15 train_loss=1.4648 test_loss=1.6832 test_acc=0.3672
final test_loss=1.6832 test_acc=0.3672 elapsed=17.28s
```

## 验证了什么

- `PatchEmbed` 把 32×32 图像变成 64 个视觉 token。
- 图像 token 与文本 prompt token 能在同一 Transformer 序列中前向和反向。
- `[CLS]` 汇总多模态信息后完成 10 类分类。
- 最终 test accuracy 36.72%，高于随机 10%。
- 该模型是综述的教学性合成实现，不对应某一篇论文的官方网络。
