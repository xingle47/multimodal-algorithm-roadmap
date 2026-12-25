# MiniFlamingo 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniFlamingo(d_model=64)`，54,410 参数
- prompt：`what is in this image?`（字符级）
- visual tokens：16 → queries 4
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，12 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\03-vision-multimodal\16-flamingo\impl\run.py
```

## 实际输出

```text
device=cuda params=54,410 visual_tokens=16 queries=4 gate_init=0
gradient_check logits_shape=(64, 10) gate_grad=True
epoch=01 test_loss=2.1081 test_acc=0.2012 gate_abs=0.0274
epoch=02 test_loss=2.0733 test_acc=0.2148 gate_abs=0.0337
epoch=03 test_loss=2.0030 test_acc=0.2363 gate_abs=0.0360
epoch=04 test_loss=1.9548 test_acc=0.2617 gate_abs=0.0372
epoch=05 test_loss=1.9035 test_acc=0.2617 gate_abs=0.0402
epoch=06 test_loss=1.9609 test_acc=0.2617 gate_abs=0.0423
epoch=07 test_loss=1.8908 test_acc=0.2949 gate_abs=0.0449
epoch=08 test_loss=1.9602 test_acc=0.2988 gate_abs=0.0460
epoch=09 test_loss=1.8877 test_acc=0.2988 gate_abs=0.0455
epoch=10 test_loss=1.9509 test_acc=0.2598 gate_abs=0.0469
epoch=11 test_loss=1.8586 test_acc=0.3184 gate_abs=0.0488
epoch=12 test_loss=1.9338 test_acc=0.2930 gate_abs=0.0498
final test_loss=1.9338 test_acc=0.2930 gate_abs=0.0498 elapsed=1.80s
```

## 验证了什么

- 16 个视觉 token 被 resampler 压成 4 个 query。
- 输出 shape 是 `(64, 10)`。
- 反向传播后 `gate.grad` 不为空，`gate_grad=True`。
- gate 从初始 0 打开到 `gate_abs≈0.0498`。
- 最终 test accuracy 29.30%。
