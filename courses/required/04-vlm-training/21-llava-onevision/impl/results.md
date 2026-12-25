# LLaVA-OneVision AnyRes 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniLLaVAOneVision(d_model=64, n_heads=4)`，95,626 参数
- 优化：AdamW，lr=2e-3，batch=64，8 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\21-llava-onevision\impl\run.py
```

## 实际输出

```text
device=cuda params=95,626
grid=(1, 1) crops_with_thumbnail=2 visual_tokens=128
grid=(1, 2) crops_with_thumbnail=3 visual_tokens=96
grid=(2, 1) crops_with_thumbnail=3 visual_tokens=96
grid=(2, 2) crops_with_thumbnail=5 visual_tokens=80
auto_grid=(2, 2) crops=5 per_crop=16 projector_input=(2, 80, 64)
epoch=01 test_loss=1.8925 test_acc=0.2910
epoch=02 test_loss=1.9127 test_acc=0.3340
epoch=03 test_loss=1.7801 test_acc=0.3281
epoch=04 test_loss=1.8143 test_acc=0.3242
epoch=05 test_loss=1.7119 test_acc=0.3652
epoch=06 test_loss=1.7153 test_acc=0.3379
epoch=07 test_loss=1.7260 test_acc=0.3594
epoch=08 test_loss=1.7181 test_acc=0.3496
final test_loss=1.7181 test_acc=0.3496 elapsed=12.50s
```

## 验证了什么

- 候选网格的 token 数发生变化：128 / 96 / 96 / 80。
- 自动网格为 (2,2)，5 个 crop（4 tile + 1 thumbnail）。
- projector 输入 shape 为 `(2,80,64)`。
- 最终 CIFAR 测试准确率 34.96%。
