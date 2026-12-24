# MiniFlorence2 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniFlorence2(vocab_size=16, d_model=64, n_heads=4, max_len=8)`，106,448 参数
- 训练：8 epochs，batch=64，AdamW lr=2e-3，AdamW weight_decay=1e-4

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\01-generation\26-florence-2\impl\run.py
```

## 实际输出

```text
device=cuda params=106,448 vocab=16 task_tokens=(CLS=2,DESC=3)
epoch=01 train_loss=1.3492 class_acc=0.2051 class_seq=0.2051 desc_pair=0.2539 desc_seq=0.2539
epoch=02 train_loss=0.9131 class_acc=0.2266 class_seq=0.2266 desc_pair=0.1992 desc_seq=0.1992
epoch=03 train_loss=0.8646 class_acc=0.2637 class_seq=0.2637 desc_pair=0.2441 desc_seq=0.2441
epoch=04 train_loss=0.8351 class_acc=0.2871 class_seq=0.2871 desc_pair=0.2773 desc_seq=0.2773
epoch=05 train_loss=0.8075 class_acc=0.3184 class_seq=0.3184 desc_pair=0.2969 desc_seq=0.2969
epoch=06 train_loss=0.7888 class_acc=0.2852 class_seq=0.2852 desc_pair=0.3047 desc_seq=0.3047
epoch=07 train_loss=0.7763 class_acc=0.2656 class_seq=0.2656 desc_pair=0.3027 desc_seq=0.3027
epoch=08 train_loss=0.7731 class_acc=0.3203 class_seq=0.3203 desc_pair=0.3340 desc_seq=0.3340
RESULT class_acc=0.3203 class_seq=0.3203 desc_pair=0.3340 desc_seq=0.3340 elapsed=17.72s
```

## 验证了什么

- `<CLS>` 任务 token 生成 `[class_token, EOS]`；
- `<DESC>` 任务 token 生成 `[group_token, class_token, EOS]`；
- 两个任务复用同一图像编码器和同一 decoder，只通过 task token 切换输出格式；
- desc 的两个 token 同时正确率为 33.4%，class 准确率 32.0%；
- 描述 token 是结构化词级 token，不是自然语言句子。
