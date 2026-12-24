# ImageBind 最小实现：图像锚定的三模态共享空间

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> ImageBind 只使用图像与其他模态的配对数据，把多种模态绑定到同一嵌入空间。本课用图像、文本和伪音频三种模态做玩具实验，并验证未直接配对的 text↔audio 是否也能检索。

## 1. 一句话理解

以图像为锚点，分别训练 图像↔文本 和 图像↔音频 的对比对齐；由于两种模态都被拉到同一个图像空间，训练后它们之间也能互相检索。

## 2. 数据流

```text
图像 → ImageEncoder  → L2 normalize → image_emb (B,64)
文本 → TextEncoder   → L2 normalize → text_emb  (B,64)
伪音频 → AudioEncoder → L2 normalize → audio_emb (B,64)

训练只使用：
  clip_loss(image_emb, text_emb)
  clip_loss(image_emb, audio_emb)

评估额外检查（未直接训练）：
  text_emb ↔ audio_emb 检索
```

## 3. 伪音频是什么

CIFAR 没有真实音频。本课为 10 个类别各生成一个 32 维随机“音频原型”，样本音频为：

```text
audio(image) = prototype[label] + 0.15 * Gaussian noise
```

因此音频编码器确实能收到类别信息，但它只是教学用的伪模态，不代表真实声音。

## 4. 核心函数

### 4.1 三个编码器

- `ImageEncoder`：小型 CNN，输出 64 维；
- `TextEncoder`：字符 embedding + masked mean + MLP；
- `AudioEncoder`：32 → 64 的 MLP。

### 4.2 `MiniImageBind`

三个 `encode_*` 方法都输出 L2 归一化向量；`logit_scale` 是可学习温度。

### 4.3 `clip_loss`

对称对比损失：图像↔文本、图像↔音频各算一次，然后相加作为训练目标。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test。
- 模型：`MiniImageBind(audio_dim=32, d_model=64)`，72,449 参数。
- 批量：每步从 10 个类别各取 1 张图，形成 10 对。
- 训练：600 steps，AdamW lr=2e-3。
- 初始指标：`i2t=0.0801 i2a=0.1191 t2a=0.2000 a2t=0.1000 t2i=0.1000 a2i=0.1000`。
- 最终指标：`i2t=0.3633 i2a=0.3906 t2a=1.0000 a2t=1.0000 t2i=0.6000 a2i=0.8000`。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- i2t 和 i2a 都高于随机 10%，说明图像同时对齐了文本和伪音频。
- t2a 和 a2t 达到 100%，说明文本和音频虽然没有直接配对，仍在共享空间中对齐，这就是 ImageBind 的 emergent alignment 玩具验证。
- 这里的 100% 很容易，因为伪音频原型是类别级随机向量；真实 ImageBind 使用真实音频/深度/热成像，难度大得多。
- `logit_scale≈9.794`，接近初始化时的 10。

## 7. 与官方实现的差异

- 官方有 6 种真实模态：图像、文本、音频、深度、热成像、IMU；
- 官方使用大规模真实配对数据和较大的视觉/语言编码器；
- 本课只实现 3 模态共享空间，伪音频由类别原型合成；
- 没有实现 ImageBind 的真实零样本生成和跨模态检索大规模评测。

本地官方代码：`courses/case-library/03-methods/61-imagebind/code/ImageBind/`；项目：<https://github.com/facebookresearch/ImageBind>。

## 8. 自测问题

1. ImageBind 为什么只用图像-模态配对就能绑定多个模态？
2. 本课的 text↔audio 检索为什么不需要直接训练？
3. 伪音频为什么不能替代真实音频？
4. 多模态对比损失的正负样本如何定义？
5. emergent zero-shot 的含义是什么？
6. 如果去掉图像锚点，文本和音频还能对齐吗？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\03-methods\61-imagebind\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 SigLIP](../../../../required/03-vision-multimodal/10-siglip/README.md) · [下一课 InstructBLIP](../../62-instructblip/README.md)。
