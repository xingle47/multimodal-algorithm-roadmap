# MiniLLaVA（线性 projector）运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniLLaVA(feature_dim=128, llm_dim=64)`，102,592 参数
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，15 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\15-llava\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=102,592 projector=linear 128->64
batch x=(64, 3, 32, 32) y=(64,)
epoch=01 train_loss=2.0731 test_loss=2.0287 test_acc=0.2012
epoch=02 train_loss=1.7881 test_loss=1.8590 test_acc=0.3223
epoch=03 train_loss=1.6601 test_loss=1.7525 test_acc=0.3242
epoch=04 train_loss=1.5592 test_loss=1.6930 test_acc=0.3945
epoch=05 train_loss=1.4851 test_loss=1.8134 test_acc=0.3301
epoch=06 train_loss=1.3838 test_loss=1.7940 test_acc=0.3789
epoch=07 train_loss=1.3212 test_loss=1.7016 test_acc=0.4082
epoch=08 train_loss=1.1951 test_loss=2.1298 test_acc=0.2656
epoch=09 train_loss=1.0750 test_loss=1.7073 test_acc=0.4746
epoch=10 train_loss=0.9907 test_loss=1.8994 test_acc=0.3945
epoch=11 train_loss=0.9124 test_loss=1.7668 test_acc=0.4336
epoch=12 train_loss=0.7673 test_loss=1.9990 test_acc=0.3633
epoch=13 train_loss=0.6911 test_loss=2.4806 test_acc=0.3809
epoch=14 train_loss=0.6117 test_loss=2.1384 test_acc=0.4316
epoch=15 train_loss=0.5251 test_loss=2.2189 test_acc=0.4414
final test_loss=2.2189 test_acc=0.4414 elapsed=16.64s
```

## 验证了什么

- ImageEncoder 输出 `(B,128)`。
- LinearProjector 输出 `(B,64)`。
- `output_embeddings` 为 `(10,64)`，点积得到 10 类 logits。
- 最终准确率 44.14%，最高单轮 47.46%。
- 训练 loss 0.5251 与 test loss 2.2189 的差距说明严重过拟合。

## 结果分析

这个实验验证的是 projector 的接口，而不是 LLaVA 的指令跟随能力。真实 LLaVA 的生成质量来自大规模预训练图像编码器、LLM 和视觉指令数据；本实验只有 2048 张 CIFAR 图像和 10 个输出 token。
