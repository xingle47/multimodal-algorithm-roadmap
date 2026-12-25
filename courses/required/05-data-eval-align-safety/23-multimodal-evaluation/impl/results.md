# 多模态评测：指标、分层、异常样本与置信区间 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\05-data-eval-align\23-multimodal-evaluation\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：1.97s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cpu seed=0 jsonl_total=560 main=360 circular=200
main answerable=320 overall_acc=0.7500 macro_acc=0.7448
torch_accuracy_check=0.7500 equal_to_accuracy=True
bootstrap1000 mean=0.7500 ci95=[0.7000, 0.8000]
per_category chart=0.9130 ocr=0.5714 reasoning=0.7500
refusal_rate=0.0278 unanswerable_refusal=0.2500 hallucination_rate=0.7500
trap n=20 total base=0.7500 all=0.7500 macro base=0.7500 all=0.7448
trap_category chart     base=0.9000 all=0.9130
trap_category ocr       base=0.6000 all=0.5714
trap_category reasoning base=0.7500 all=0.7500
circular_eval n=200 normal=0.4900 circular=0.6125
judge strict=0.2750 lenient=0.7500 disagreement=0.4750
time=0.06s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
