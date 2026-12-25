# MiniPaliGemma Prefix-LM 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniPaliGemma(d_model=64, n_heads=4, n_layers=2)`，77,962 参数
- prompt：`what is in this image?`（字符级）
- 优化：AdamW，lr=2e-3，weight_decay=1e-4，batch=64，10 epochs

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\69-paligemma\impl\run.py
```

## 实际输出

```text
device=cuda params=77,962 prefix=image+prompt answer=1_token
epoch=01 test_loss=1.9552 test_acc=0.2344
epoch=02 test_loss=1.8513 test_acc=0.3281
epoch=03 test_loss=1.8362 test_acc=0.2969
epoch=04 test_loss=1.7904 test_acc=0.3398
epoch=05 test_loss=1.7606 test_acc=0.3379
epoch=06 test_loss=1.7048 test_acc=0.3711
epoch=07 test_loss=1.7025 test_acc=0.3652
epoch=08 test_loss=1.6798 test_acc=0.3672
epoch=09 test_loss=1.6736 test_acc=0.3594
epoch=10 test_loss=1.8301 test_acc=0.3496
final test_loss=1.8301 test_acc=0.3496 elapsed=16.95s
```

## 验证了什么

- 图像+prompt prefix 内部可以双向注意。
- ANSWER token 可以读取整个 prefix。
- prefix token 被 mask 阻止看到 ANSWER。
- `src_key_padding_mask` 屏蔽了 prompt padding。
- 最终 test accuracy 34.96%，最高单轮 37.11%。
