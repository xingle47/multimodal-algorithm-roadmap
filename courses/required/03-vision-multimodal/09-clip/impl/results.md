# MiniCLIP 运行结果

## 运行环境

- 环境：项目 `.venv`（复用系统 CUDA PyTorch）
- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniCLIP(vocab_size=21, embed_dim=128)`，145,921 参数
- 训练：每类抽一张图，batch=10，600 steps，AdamW lr=3e-3

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\09-clip\impl\run.py
```

## 实际输出

```text
device=cuda train=(2048, 3, 32, 32) test=(512, 3, 32, 32)
params=145,921 vocab_size=21 prompts=10
prompt examples: ['a photo of a airplane', 'a photo of a automobile']
step=0000 test_acc=0.0859
step=0050 loss=1.8551 test_acc=0.2773 logit_scale=13.81
step=0100 loss=1.9419 test_acc=0.3223 logit_scale=13.80
step=0150 loss=2.0496 test_acc=0.2656 logit_scale=13.64
step=0200 loss=1.9133 test_acc=0.2422 logit_scale=13.63
step=0250 loss=1.6971 test_acc=0.2715 logit_scale=13.46
step=0300 loss=1.4095 test_acc=0.3066 logit_scale=13.42
step=0350 loss=1.8494 test_acc=0.3418 logit_scale=13.45
step=0400 loss=1.6616 test_acc=0.3262 logit_scale=13.32
step=0450 loss=1.5473 test_acc=0.3652 logit_scale=13.35
step=0500 loss=1.9315 test_acc=0.3105 logit_scale=13.38
step=0550 loss=1.3217 test_acc=0.3203 logit_scale=13.30
step=0600 loss=1.8036 test_acc=0.3613 logit_scale=13.26
final test_acc=0.3613 elapsed=2.95s
```

## 验证了什么

- 图像 `(10,3,32,32)` 和文本 `(10,L)` 能分别编码成 `(10,128)` 的单位向量。
- 对称对比 loss 能反传到图像编码器、文本编码器和 `logit_scale`。
- 初始零样本准确率 8.59%，训练后提升到 36.13%，高于 10 类随机猜测。
- 整个实验耗时 2.95 秒，适合反复改结构。

## 现象分析

- 训练 loss 每步波动，是因为训练 batch 只有 10 对，且每步重新采样图像。
- `logit_scale` 从 13.81 缓慢降到 13.26，说明温度也在被优化。
- 文本编码器是字符级 mean pool，类别名之间只有少量字符差异；这限制了准确率，但足以验证对比学习机制。
- 该实验没有用大规模预训练、ResNet/ViT 图像骨干或 Transformer 文本骨干，因此不能和原 CLIP 的零样本性能直接比较。

## 可以继续做的实验

- 增加 prompt 模板并做文本特征平均（prompt ensembling）。
- 增大每类采样数量，改成类原型分类，观察效果。
- 用预训练 ResNet 替换 CNN 图像编码器。
- 换成更长的文本编码器并比较批次大小对 loss 的影响。
