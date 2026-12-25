# 长视频理解：视觉 token 压缩、时间定位与长上下文 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\03-video\40-long-video-understanding\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：28.10s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda
train video=(512, 32, 8, 8) test=(256, 32, 8, 8) tasks=4 symbols=8 chance=0.125
method        tokens    acc  kv_mb latency_ms
uniform            8 0.1914   3.06      0.013
uniform           16 0.1992   6.12      0.007
uniform           32 0.2031  12.25      0.009
keyframe           8 0.5664   3.06      0.014
keyframe          16 0.6055   6.12      0.015
keyframe          32 0.5664  12.25      0.019
spatial_pool       8 0.1953   3.06      0.018
spatial_pool      16 0.1992   6.12      0.015
spatial_pool      32 0.1992  12.25      0.005
temporal_pool      8 0.1992   3.06      0.005
temporal_pool     16 0.1992   6.12      0.016
temporal_pool     32 0.1992  12.25      0.013
perceiver          8 0.2852   3.06      0.006
perceiver         16 0.2305   6.12      0.010
perceiver         32 0.2344  12.25      0.008
streaming_mem      8 0.2070   3.06      0.017
uniform_64f        8 0.2109   3.06      0.004
elapsed=25.96s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
