# Qwen2.5-Omni 最小实现：TMRoPE 时间对齐

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> Qwen2.5-Omni 处理文本、图像、音频和视频，并强调 Thinker/Talker 与 TMRoPE。本课实现最小 TMRoPE（时间 + 高 + 宽）及一个 CIFAR 派生的三模态分类实验，重点检查时间索引的单调性和音视频对齐。

## 1. 一句话理解

TMRoPE 把位置从 M-RoPE 的 (height, width) 扩展为 (time, height, width)：文本/音频只有时间轴，视频帧既有时间也有 2D patch 位置；不同模态在同一个时间轴上对齐。

## 2. 数据流

```text
文本 prompt "what is this?" (13 chars) → text tokens, positions (t=0..12, h=0, w=0)
CIFAR 图 → 4 个平移帧 → FrameEncoder(8x8 conv) → 每帧 4x4=16 个 video tokens
4 个平移帧 → 4x4 灰度池化 → 每帧 16 维伪音频 → AudioEncoder → 1 个 audio token
按时间交错：
  [text tokens] + [audio_0, video_0*16] + ... + [audio_3, video_3*16]
→ 每层执行 TMRoPE 旋转到 Q/K
→ Transformer × 2 → mean pool → 10 类
```

总序列长度 `13 + 4*(1+16) = 81`。

## 3. TMRoPE 位置分配

- 文本 token：`t=0..12`，`h=0,w=0`；
- 帧 `f`（f=0..3）：时间 `t=13+f`；
  - 音频 token 位置 `(t,0,0)`；
  - 视频 16 个 patch 位置 `(t,h,w)`，`h,w∈{0..3}`；
- 音频帧 `f` 和视频帧 `f` 共享同一个 `t=13+f`，保证时间对齐。

## 4. 核心函数

### 4.1 `TMRoPE`

把 head_dim 分成 temporal/height/width 三组频率，对 Q、K 做旋转。head_dim=16、频率轴为 `4t+2h+2w`。

### 4.2 `RoPEBlock`

QKV 投影后对 Q/K 施加 TMRoPE，再执行缩放点积注意力、输出投影和 FFN。

### 4.3 `MiniQwen25Omni`

- FrameEncoder：8×8 卷积，每帧产 4×4=16 个视觉 token；
- AudioEncoder：把 16 维伪音频编码成 1 个 token；
- Text embedding：固定 prompt 的字符 token；
- 按时间交错拼接后经过两个 RoPE block 分类。

## 5. 实验

- 数据：CIFAR-10 小样本，2048 train / 512 test；每张图滚移成 4 个伪视频帧。
- 伪音频：每帧的 4×4 灰度自适应平均池化，得到 16 维特征；**不是真实音频**。
- 位置检查：`time_range=(0,16)`，`time_values=17`，`monotonic=True`，`audio_video_aligned=True`，`patch_grid=4x4`。
- 模型：`MiniQwen25Omni(d_model=64,n_heads=4,n_frames=4,patch_size=8)`，86,154 参数。
- 训练：8 epochs，batch=64，AdamW lr=2e-3。
- 最终：`test_acc=0.3633`，耗时 17.92s。
- 完整日志：[results.md](results.md)。

## 6. 如何解释结果

- 时间为 0..16 共 17 个取值，整个 81-token 序列上的时间坐标非递减；
- 音频帧 f 与视频帧 f 的 16 个 patch token 都使用相同的 `t`，对齐检查为 True；
- 分类准确率 36.33% 是在伪视频帧和伪音频上的玩具结果，不代表 Qwen2.5-Omni 真实全模态能力；
- 本课的主要验证对象是 TMRoPE 的位置语义，而不是语音生成质量。

## 7. 与官方实现的差异

- 官方 Qwen2.5-Omni 有 Thinker/Talker、真实音频编码器、视觉编码器、TMRoPE 多模态训练和流式语音解码；
- 本课没有真实音频、没有 Thinker/Talker、没有语音生成和流式调度；
- 伪音频由图像灰度池化得到，伪视频帧由位移生成；
- 只保留最小 3D RoPE 和音视频时间对齐。

本地官方代码：`courses/electives/02-audio/36-qwen2.5-omni/code/Qwen2.5-Omni/`；项目：<https://github.com/QwenLM/Qwen2.5-Omni>。

## 8. 自测问题

1. TMRoPE 中 t/h/w 三个坐标分别给哪些 token 使用？
2. 为什么音频帧和视频帧需要共享时间坐标？
3. TMRoPE 如何从 M-RoPE 扩展而来？
4. 为什么流式语音需要时间对齐和 token 级延迟控制？
5. 本课为什么不能用 36.33% 评价真实 Omni 模型？
6. Thinker 和 Talker 在完整系统中分别承担什么职责？

## 9. 运行

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\02-audio\36-qwen2.5-omni\impl\run.py
```

返回 [课程 README](../README.md) · [课程总览](../../../../README.md) · [上一课 Janus](../../../01-generation/32-janus/README.md) · [下一课 ColPali](../../../04-retrieval-doc/42-colpali/README.md)。
