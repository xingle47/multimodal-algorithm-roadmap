# SigLIP vs CLIP 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniCLIP(d_model=64)`：小型图像 CNN + 字符文本编码器
- 训练：500 steps；每步按类抽 1 张图（batch=4 或 10）
- 文本：10 条 `a photo of a {class}`，字符级

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\12-siglip\impl\run.py
```

## 实际输出

```text
config=sigmoid batch=4 step=100 loss=0.5172
config=sigmoid batch=4 step=200 loss=0.5622
config=sigmoid batch=4 step=300 loss=0.4553
config=sigmoid batch=4 step=400 loss=0.5364
config=sigmoid batch=4 step=500 loss=0.4901
RESULT loss=sigmoid batch=4 before_i2t=0.0957 before_t2i=0.1000 i2t=0.2910 t2i=0.4000 elapsed=1.85s
config=sigmoid batch=10 step=100 loss=0.3103
config=sigmoid batch=10 step=200 loss=0.3078
config=sigmoid batch=10 step=300 loss=0.2921
config=sigmoid batch=10 step=400 loss=0.2552
config=sigmoid batch=10 step=500 loss=0.2566
RESULT loss=sigmoid batch=10 before_i2t=0.0957 before_t2i=0.1000 i2t=0.3516 t2i=0.4000 elapsed=1.50s
config=softmax batch=4 step=100 loss=1.1990
config=softmax batch=4 step=200 loss=1.2680
config=softmax batch=4 step=300 loss=1.1251
config=softmax batch=4 step=400 loss=1.3628
config=softmax batch=4 step=500 loss=1.1475
RESULT loss=softmax batch=4 before_i2t=0.0957 before_t2i=0.1000 i2t=0.2266 t2i=0.4000 elapsed=1.44s
config=softmax batch=10 step=100 loss=2.1556
config=softmax batch=10 step=200 loss=2.0702
config=softmax batch=10 step=300 loss=1.7651
config=softmax batch=10 step=400 loss=1.6128
config=softmax batch=10 step=500 loss=1.6815
RESULT loss=softmax batch=10 before_i2t=0.0957 before_t2i=0.1000 i2t=0.3633 t2i=0.7000 elapsed=1.49s
```

## 验证了什么

- 同一套编码器和同一批数据分别用 `SigmoidLoss`、`SoftmaxLoss` 训练。
- batch=4 和 batch=10 两种设置都完成了训练和双向检索评估。
- batch=4 时 sigmoid loss 的 i2t R@1 更高；batch=10 时两者接近且 softmax 略高。
- 这是一个小规模 toy 对比，不能复现 SigLIP 论文的大规模主张；loss 数值本身来自不同目标，不能直接比较大小。
