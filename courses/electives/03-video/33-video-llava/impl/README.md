# Video-LLaVA 最小实现：图像/视频共享 projector 与时间位置编码

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Video-LLaVA 用统一的视觉表示处理图像和视频，核心思想是“对齐后再投影”。本课实现图像和伪视频两条输入路径，把它们送入同一个 projector，并给视频 token 加帧时间位置编码。

## 1. 一句话理解

图像和视频帧分别编码，但最终都经过同一个 projector 变成同一种视觉 token 序列，这样同一个语言模型接口可以同时接收图像和视频。

## 2. 数据流

### 图像分支

```text
图像 (B,3,32,32)
  → Conv4x4 → 8x8 = 64 tokens (B,64,64)
  → LayerNorm → shared projector → (B,64,64) → mean → head
```

### 视频分支

```text
伪视频 (B,4,3,32,32)
  → 每帧 Conv8x8 → 4x4 = 16 tokens
  → + frame time embedding → LayerNorm
  → 4×16 = 64 tokens (B,64,64)
  → 同一个 shared projector → (B,64,64) → mean → 同一个 head
```

## 3. 为什么共享 projector

- 语言模型只接受一种视觉输入接口；如果图像和视频各用一套 projector，就难以共享同一个 LLM；
- 图像与视频内容语义相同，帧序列应进入同一个视觉-语言空间；
- 时间位置编码补足帧顺序信息，而图像路径不需要帧时间。

## 4. 核心函数

### 4.1 `MiniVideoLLaVA`

- 图像与视频各自的 patch Conv（4×4 与 8×8）；
- `time_embedding` 给 4 个视频帧加时间位置；
- 图像和视频共用 `projector` 和分类 `head`。

### 4.2 共享 projector

`Linear(D,D) → GELU → Linear(D,D)`，同时作用于图像和视频 token 序列。

### 4.3 伪视频

每张 CIFAR 图像 roll 出 4 帧，作为教学用的短伪视频。

## 5. 实验

- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test；图像标准化。
- 模型：`MiniVideoLLaVA(d_model=64,n_frames=4)`，24,970 参数。
- 训练：8 epochs，batch=64，AdamW lr=2e-3；同时优化图像分支和视频分支交叉熵。
- 形状检查：
  - `img_tokens=(2,64,64)`、`vid_tokens=(2,64,64)`；
  - `img_proj=(2,64,64)`、`vid_proj=(2,64,64)`；
  - `img_logits=(2,10)`、`vid_logits=(2,10)`。
- 最终：`image_acc=0.3145`、`video_acc=0.3008`，耗时 4.16s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 图像和视频输出 token 数都为 64，batch 维、projector 输入输出 shape 一致；
- 共享 projector 的梯度来自两个分支，图像输入和视频输入都能走同一条视觉-语言接口；
- 图像与视频准确率都在 30% 左右，说明共享投影器和分类头可以同时处理两种输入；
- 这里的视频只是图像平移伪帧，分类头是玩具头，不是完整 VLM 生成。

## 7. 与官方实现的差异

- 官方 Video-LLaVA 基于 LanguageBind 先对齐图像/视频 encoder，再使用共享 projector 接入 7B LLM；
- 本课没有预训练对齐目标，只共享 projector 和分类头；
- 没有语言模型、指令微调、真实视频采样或视频问答；
- 重点是验证共享 projector 的输入 shape、时间位置编码和双分支训练。

本地官方代码：`courses/electives/03-video/33-video-llava/code/Video-LLaVA/`；项目：<https://github.com/PKU-YuanGroup/Video-LLaVA>。

## 8. 自测问题

1. Video-LLaVA 为什么需要图像和视频共享 projector？
2. 帧时间位置编码解决什么问题？
3. 图像 patch 数和视频 `帧数 × 每帧 patch 数` 如何对齐？
4. 长视频上下文预算如何影响帧采样和 token 数？
5. “对齐后再投影”中的 alignment 可以在哪些模态之间做？
6. 为什么图像和视频混合训练能互相增强？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\03-video\33-video-llava\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 ColPali](../../../04-retrieval-doc/36-colpali/README.md) · [返回课程总览](../../../../README.md)。
