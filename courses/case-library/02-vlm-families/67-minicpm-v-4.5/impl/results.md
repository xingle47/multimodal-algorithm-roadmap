# MiniCPM-V 4.5 3D-Resampler 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 视频：每张图 2 帧（原图 + 水平翻转）
- 模型：`MiniCPMV45(grid_size=4, d_model=64)`，26,186 参数
- query 数：16；压缩率：128 → 16
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，8 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\67-minicpm-v-4.5\impl\run.py
```

## 实际输出

```text
device=cuda videos=(2048, 2, 3, 32, 32) notes=2_frames_flip
params=26,186 queries=16 compression=128_to_16
epoch=01 test_loss=2.0199 test_acc=0.2168
epoch=02 test_loss=1.9392 test_acc=0.2930
epoch=03 test_loss=1.9174 test_acc=0.2871
epoch=04 test_loss=1.8593 test_acc=0.3320
epoch=05 test_loss=1.8238 test_acc=0.3086
epoch=06 test_loss=1.8221 test_acc=0.3086
epoch=07 test_loss=1.8299 test_acc=0.3184
epoch=08 test_loss=1.7779 test_acc=0.3457
final test_loss=1.7779 test_acc=0.3457 elapsed=16.38s
```

## 验证了什么

- 2 帧 × 64 patch = 128 个时空 token 被压缩为 16 个 query。
- 空间 sincos 位置和 temporal embedding 都参与了前向。
- 最终 test accuracy 34.57%。
- 这是合成视频实验，不是真实视频时序理解。
