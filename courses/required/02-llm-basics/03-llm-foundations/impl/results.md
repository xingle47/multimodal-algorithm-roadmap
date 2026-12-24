# LLM 组件：Tokenizer、归一化、激活与解码 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\02-llm-basics\03-llm-foundations\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：21.98s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda seed=0
bpe merges=200 vocab=258 first_merges=[('t', 'h'), ('o', 'u'), ('th', 'e'), ('a', 't')]
bpe chars=2000 tokens=1150 ratio=0.575 roundtrip=True
vocab_size=58 train_ids=(24000,) val_ids=(6000,)
norm probe shape_in=(2, 8, 16) rms_shape=(2, 8, 16) rms_token_mean=-0.1304 ln_token_mean=0.0000
sampling T=1.0: top1=0.602 entropy=1.170 support=7
sampling T=0.5: top1=0.860 entropy=0.491 support=7
sampling T=2.0: top1=0.370 entropy=1.675 support=7
sampling top_k=3: top1=0.665 entropy=0.832 support=3
sampling top_p=0.9: top1=0.665 entropy=0.832 support=3
lm x=(24, 48) y=(24, 48) logits=(24, 48, 58)
variant=LN+ReLU params=1060928 loss_start=4.0671 loss_end=2.6730 val=2.6223 sec=16.14
variant=LN+SwiGLU params=1060928 loss_start=4.0451 loss_end=2.6716 val=2.6285 sec=0.90
variant=RMS+SwiGLU params=1059344 loss_start=4.0550 loss_end=2.6703 val=2.5933 sec=1.17
generated_tokens=60: 'ROMEO: this IUBIN: thawouath:\nSI\nThe e hes ane iwi aronelongheten f'
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
