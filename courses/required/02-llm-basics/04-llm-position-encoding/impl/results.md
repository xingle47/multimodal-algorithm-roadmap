# 位置编码：Sinusoidal、Relative、RoPE、ALiBi、NoPE · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\02-llm-basics\04-llm-position-encoding\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：22.11s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda seed=0
rope_unit_tests={'norm_preserved': True, 'rotate_twice_negates': True, 'relative_invariant': True, 'frequency_scaling': True}
vocab=65 train_len=64 train_ids=(40000,) eval_ids=(20000,) steps=80 batch=32
lm x=(32, 64) y=(32, 64) logits=(32, 64, 65)
pos=sinusoidal params=70720 train=2.5617 L64=2.6125 L128=2.6760 L256=2.7471 entropy128=3.442 attn_dist128=30.01 sec=1.16
pos=learned    params=74816 train=2.5169 L64=2.5517 L128=2.5706 L256=2.5733 entropy128=3.119 attn_dist128=29.17 sec=0.54
pos=relative   params=71240 train=2.4040 L64=2.4727 L128=2.4897 L256=2.5097 entropy128=3.452 attn_dist128=30.15 sec=0.66
pos=rope       params=70720 train=2.2396 L64=2.3225 L128=2.3468 L256=2.4392 entropy128=1.449 attn_dist128=14.84 sec=0.67
pos=alibi      params=70720 train=2.2727 L64=2.3569 L128=2.3311 L256=2.3387 entropy128=3.147 attn_dist128=17.62 sec=0.54
pos=nope       params=70720 train=2.4242 L64=2.4868 L128=2.4982 L256=2.5137 entropy128=3.471 attn_dist128=30.50 sec=0.47
note: learned 位置表只覆盖 0..63，超出位置填零；其余方法结构外推。
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
