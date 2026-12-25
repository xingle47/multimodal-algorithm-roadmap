# MiniImageBind 三模态共享空间运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniImageBind(audio_dim=32, d_model=64)`，72,449 参数
- 伪音频：每类随机 32 维原型 + 0.15 高斯噪声
- 训练：600 steps，每步 10 类各取 1 张图，AdamW lr=2e-3

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\03-methods\72-imagebind\impl\run.py
```

## 实际输出

```text
device=cuda params=72,449 audio_dim=32
initial=i2t=0.0801 i2a=0.1191 t2a=0.2000 a2t=0.1000 t2i=0.1000 a2i=0.1000
step=100 loss=3.3367 text=1.6707 audio=1.6660
step=200 loss=3.8400 text=1.9268 audio=1.9132
step=300 loss=3.1363 text=1.5913 audio=1.5450
step=400 loss=3.3103 text=1.6520 audio=1.6584
step=500 loss=3.4275 text=1.7224 audio=1.7051
step=600 loss=3.6291 text=1.8214 audio=1.8078
final=i2t=0.3633 i2a=0.3906 t2a=1.0000 a2t=1.0000 t2i=0.6000 a2i=0.8000 elapsed=2.74s
test_audio_shape=(512, 32) logit_scale=9.794
```

## 验证了什么

- 训练时只使用 image-text 和 image-audio 配对。
- 图像到文本/音频的检索都高于随机。
- 文本到音频（未直接训练）达到 100% R@1，证明共享空间中的 emergent alignment 数据流成立。
- 但伪音频是合成模态，100% 不能代表真实音频难度。
