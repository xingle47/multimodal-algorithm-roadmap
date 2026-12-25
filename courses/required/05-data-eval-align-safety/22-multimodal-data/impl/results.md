# 多模态数据工程：过滤、去重、配比与许可 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\05-data-eval-align\22-multimodal-data\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：3.58s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cpu seed=0 synthetic image=(2200, 24) text=(2200, 24)
filter[size   ] kept=2067 rate=0.9395
filter[aspect ] kept=1888 rate=0.8582
filter[caption] kept=1723 rate=0.7832
filter[clip   ] kept=1000 rate=0.4545
filter[dedup  ] kept= 909 rate=0.4132
pseudo_clip_mean=0.5131 threshold=0.35
train_pool no_filter=2200 filtered=909
no_filter loss=3.0024 R@1=0.8457 mean_rank=1.35 ood_R@1=0.2852
filtered  loss=0.5256 R@1=0.9082 mean_rank=1.20 ood_R@1=0.3223
delta R@1=+0.0625 ood_R@1=+0.0371 time=1.50s
params_dual_encoder=6320
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
