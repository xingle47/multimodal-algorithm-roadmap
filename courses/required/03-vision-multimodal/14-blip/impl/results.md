# MiniBLIP ITM 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniBLIP(vocab_size=21, d_model=64, n_heads=4)`，110,273 参数
- 训练：batch=32，400 steps，AdamW lr=2e-3
- 评测：每张测试图与 10 个类别 prompt 做 ITM 匹配，取最高分作为预测

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\14-blip\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=110,273 vocab_size=21
step=0000 ranking_acc=0.1250
step=0050 loss=0.6934 ranking_acc=0.1250
step=0100 loss=0.6874 ranking_acc=0.1250
step=0150 loss=0.6908 ranking_acc=0.0918
step=0200 loss=0.6047 ranking_acc=0.1641
step=0250 loss=0.6025 ranking_acc=0.1855
step=0300 loss=0.5493 ranking_acc=0.2285
step=0350 loss=0.6369 ranking_acc=0.1738
step=0400 loss=0.5545 ranking_acc=0.2520
final ranking_acc=0.2520 elapsed=2.64s
```

## 验证了什么

- 视觉 token 形状 `(B,64,64)`，文本 token 加 `[CLS]` 后为 `(B,L+1,64)`。
- 文本自注意力和文本→图像交叉注意力能正常前向/反向。
- 配对二分类 loss 能训练，10 类匹配排名从初始 12.5% 提升到 25.2%。
- 单次实验约 2.6 秒，适合修改负样本策略后快速复跑。

## 结果分析

这个实验只实现了 BLIP 的 ITM 分支，且图像编码器从零训练，因此 25.2% 不是“BLIP 的效果”，而是说明：

1. 图文匹配的交叉注意力结构可以跑通；
2. 即使只有 400 步和 110k 参数，排名也高于随机 10%；
3. 要达到可用水平，需要 ITC/ITM/LM 联合预训练、更多数据、硬负样本和更强视觉编码器。
