# MiniQwen25Omni TMRoPE 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 伪视频：每张 CIFAR 图滚移 4 次，形成 4 帧；每帧编码为 16 个 visual token
- 伪音频：每帧 4×4 灰度自适应平均池化，得到 16 维特征（不是真实音频）
- 模型：`MiniQwen25Omni(d_model=64,n_heads=4,n_frames=4,patch_size=8)`，86,154 参数
- 训练：8 epochs，batch=64，AdamW lr=2e-3

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\02-audio\31-qwen2.5-omni\impl\run.py
```

## 实际输出

```text
TMRoPE prompt_tokens=13 frames=4 audio_tokens=4 video_tokens=64 seq_len=81
time_range=(0,16) time_values=17 monotonic=True audio_video_aligned=True patch_grid=4x4
device=cuda params=86,154 text_vocab=8 tmrope_axes=4t+2h+2w
epoch=01 train_loss=2.1368 test_acc=0.2617
epoch=02 train_loss=1.9791 test_acc=0.3340
epoch=03 train_loss=1.8961 test_acc=0.3633
epoch=04 train_loss=1.8255 test_acc=0.3613
epoch=05 train_loss=1.7490 test_acc=0.3535
epoch=06 train_loss=1.7234 test_acc=0.3672
epoch=07 train_loss=1.6667 test_acc=0.3613
epoch=08 train_loss=1.6138 test_acc=0.3633
RESULT monotonic=True aligned=True test_acc=0.3633 elapsed=17.92s
```

## 验证了什么

- 文本 13 个 token；4 个音频 token；4×16=64 个视频 token；总长 81；
- 时间坐标覆盖 0..16 共 17 个取值，整个拼接序列时间单调不降；
- 音频帧 f 与视频帧 f 的 16 个 patch token 使用相同时间坐标，对齐检查为 True；
- 3D RoPE 频率轴 4 个给 time、2 个给 height、2 个给 width；
- 最终分类准确率 36.33%；该数值是伪音视频玩具实验，不代表官方 Qwen2.5-Omni 性能。
