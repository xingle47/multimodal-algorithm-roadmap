# OCR 与文档理解：OCR-free、版面与结构化输出 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\04-retrieval-doc\37-ocr-document-understanding\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：31.84s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda train=(900, 1, 32, 128) test=(200, 1, 32, 128) vocab=17
gold_sample=8FD8 margin=6 cell=32
params seq2seq=134609 chunk=24401
loss seq2seq 3.012->0.004 chunk 2.842->0.251
seq2seq exact_match=0.930 cer=0.018
chunk   exact_match=0.755 cer=0.070
sample gold=8FD8 seq2seq=8FD8 chunk=8FD8
layout mode=none pairwise=0.483 exact_order=0.008 top1=0.141 loss=0.695->0.633
layout mode=1d   pairwise=0.873 exact_order=0.094 top1=0.602 loss=0.704->0.139
layout mode=2d   pairwise=1.000 exact_order=1.000 top1=1.000 loss=0.698->0.004
elapsed=29.57s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
