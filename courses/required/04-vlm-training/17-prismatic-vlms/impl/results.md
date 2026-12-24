# MiniVLM Prismatic 消融运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniVLM(d_vision=128, d_model=64)`，语言骨干固定为 2 层 Transformer
- 训练：5 epochs/配置，batch=64，AdamW lr=2e-3
- 配置：projector∈{linear, mlp} × visual_tokens∈{4,16,64}

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\required\04-vlm-training\17-prismatic-vlms\impl\run.py
```

## 实际输出

```text
device=cuda prompt_vocab=13
projector=linear tokens=4 epoch=01 test_loss=2.0745 test_acc=0.2148
projector=linear tokens=4 epoch=02 test_loss=2.0330 test_acc=0.2383
projector=linear tokens=4 epoch=03 test_loss=1.9938 test_acc=0.2715
projector=linear tokens=4 epoch=04 test_loss=1.9914 test_acc=0.2656
projector=linear tokens=4 epoch=05 test_loss=1.9406 test_acc=0.3125
RESULT projector=linear tokens=4 params=89,354 test_acc=0.3125 elapsed=16.20s
projector=linear tokens=16 epoch=01 test_loss=2.0289 test_acc=0.1934
projector=linear tokens=16 epoch=02 test_loss=1.9207 test_acc=0.3145
projector=linear tokens=16 epoch=03 test_loss=1.9191 test_acc=0.2754
projector=linear tokens=16 epoch=04 test_loss=1.8914 test_acc=0.2969
projector=linear tokens=16 epoch=05 test_loss=1.8737 test_acc=0.3223
RESULT projector=linear tokens=16 params=89,354 test_acc=0.3223 elapsed=0.81s
projector=linear tokens=64 epoch=01 test_loss=1.9948 test_acc=0.2285
projector=linear tokens=64 epoch=02 test_loss=1.8415 test_acc=0.3008
projector=linear tokens=64 epoch=03 test_loss=1.8121 test_acc=0.3086
projector=linear tokens=64 epoch=04 test_loss=1.7822 test_acc=0.3457
projector=linear tokens=64 epoch=05 test_loss=1.7890 test_acc=0.3418
RESULT projector=linear tokens=64 params=89,354 test_acc=0.3418 elapsed=0.80s
projector=mlp tokens=4 epoch=01 test_loss=2.1137 test_acc=0.1738
projector=mlp tokens=4 epoch=02 test_loss=2.0419 test_acc=0.2051
projector=mlp tokens=4 epoch=03 test_loss=2.0138 test_acc=0.2598
projector=mlp tokens=4 epoch=04 test_loss=2.0014 test_acc=0.2363
projector=mlp tokens=4 epoch=05 test_loss=1.9673 test_acc=0.2441
RESULT projector=mlp tokens=4 params=93,514 test_acc=0.2441 elapsed=0.83s
projector=mlp tokens=16 epoch=01 test_loss=2.0454 test_acc=0.2422
projector=mlp tokens=16 epoch=02 test_loss=1.9941 test_acc=0.2461
projector=mlp tokens=16 epoch=03 test_loss=1.9278 test_acc=0.2637
projector=mlp tokens=16 epoch=04 test_loss=1.9693 test_acc=0.2891
projector=mlp tokens=16 epoch=05 test_loss=1.8691 test_acc=0.2930
RESULT projector=mlp tokens=16 params=93,514 test_acc=0.2930 elapsed=0.83s
projector=mlp tokens=64 epoch=01 test_loss=1.9878 test_acc=0.2578
projector=mlp tokens=64 epoch=02 test_loss=1.8996 test_acc=0.2930
projector=mlp tokens=64 epoch=03 test_loss=1.8128 test_acc=0.3223
projector=mlp tokens=64 epoch=04 test_loss=2.0045 test_acc=0.2402
projector=mlp tokens=64 epoch=05 test_loss=1.8525 test_acc=0.3125
RESULT projector=mlp tokens=64 params=93,514 test_acc=0.3125 elapsed=0.84s
summary:
projector=linear tokens=4 params=89,354 test_acc=0.3125 test_loss=1.9406 elapsed=16.20s
projector=linear tokens=16 params=89,354 test_acc=0.3223 test_loss=1.8737 elapsed=0.81s
projector=linear tokens=64 params=89,354 test_acc=0.3418 test_loss=1.7890 elapsed=0.80s
projector=mlp tokens=4 params=93,514 test_acc=0.2441 test_loss=1.9673 elapsed=0.83s
projector=mlp tokens=16 params=93,514 test_acc=0.2930 test_loss=1.8691 elapsed=0.83s
projector=mlp tokens=64 params=93,514 test_acc=0.3125 test_loss=1.8525 elapsed=0.84s
```

> 计时说明：第一组配置包含 CUDA 初始化开销；后续配置约 0.8s，不能直接用这两个时间比较模型速度。此表主要用于准确率/参数量对比。
