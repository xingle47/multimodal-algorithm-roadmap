# LLM 推理效率：KV Cache、GQA、FlashAttention、量化与 MoE · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\02-llm-basics\07-llm-inference-efficiency\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：18.30s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda note=random_weights_toy_no_training
MHA: kv_heads=4 params=148160 q=(1, 4, 16, 16) kv=(1, 4, 16, 16) max_diff=3.58e-07
MQA: kv_heads=1 params=135872 q=(1, 4, 16, 16) kv=(1, 1, 16, 16) max_diff=4.77e-07
GQA: kv_heads=2 params=139968 q=(1, 4, 16, 16) kv=(1, 2, 16, 16) max_diff=3.58e-07
kv_cache_formula: batch=1 fp16, seq scaling
  seq=  256 toy_kv=128.0KB example_32L_kv=32.0MB
  seq=  512 toy_kv=256.0KB example_32L_kv=64.0MB
  seq= 1024 toy_kv=512.0KB example_32L_kv=128.0MB
  seq= 2048 toy_kv=1024.0KB example_32L_kv=256.0MB
  seq= 4096 toy_kv=2048.0KB example_32L_kv=512.0MB
measured_mha_seq512=524288B formula=524288B equal=True
decode MHA batch=1 prefill_ms=2.05 per_token_ms=1.385
decode MHA batch=4 prefill_ms=3.37 per_token_ms=1.368
decode MQA batch=1 prefill_ms=1.49 per_token_ms=1.500
decode MQA batch=4 prefill_ms=1.82 per_token_ms=1.566
decode GQA batch=1 prefill_ms=1.09 per_token_ms=1.534
decode GQA batch=4 prefill_ms=1.25 per_token_ms=1.583
fake_quant_int8: logit_mse=5.38e-06 max_abs=9.81e-03 weight_bytes fp32=294912 int8_scale=77824
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
