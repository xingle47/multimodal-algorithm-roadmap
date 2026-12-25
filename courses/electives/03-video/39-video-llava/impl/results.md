# MiniVideoLLaVA 共享 projector 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 伪视频：每张图位移成 4 帧；每帧 16 个视觉 token，共 64 个
- 模型：`MiniVideoLLaVA(d_model=64, n_frames=4)`，24,970 参数
- 训练：8 epochs，batch=64，AdamW lr=2e-3

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\03-video\39-video-llava\impl\run.py
```

## 实际输出

```text
device=cuda params=24,970 img_tokens=(2, 64, 64) vid_tokens=(2, 64, 64) img_proj=(2, 64, 64) vid_proj=(2, 64, 64) img_logits=(2, 10) vid_logits=(2, 10)
epoch=01 loss=4.3375 image_acc=0.2363 video_acc=0.2246
epoch=02 loss=4.0473 image_acc=0.3145 video_acc=0.2988
epoch=03 loss=3.9304 image_acc=0.2676 video_acc=0.2715
epoch=04 loss=3.8484 image_acc=0.3164 video_acc=0.3047
epoch=05 loss=3.7744 image_acc=0.3086 video_acc=0.3262
epoch=06 loss=3.7484 image_acc=0.3145 video_acc=0.3359
epoch=07 loss=3.6985 image_acc=0.3281 video_acc=0.3418
epoch=08 loss=3.6552 image_acc=0.3145 video_acc=0.3008
RESULT image_acc=0.3145 video_acc=0.3008 elapsed=4.16s
```

## 验证了什么

- 图像输入和 4 帧伪视频输入都产生 64 个视觉 token，形状为 `(B,64,64)`；
- 两者经过同一个 projector，输出形状都是 `(B,64,64)`；
- 视频帧通过 `time_embedding` 注入时间位置；
- 最终图像分支准确率 31.45%，视频分支准确率 30.08%；
- 这是共享 projector 和伪视频的玩具验证，不是完整的 Video-LLaVA 对齐预训练。
