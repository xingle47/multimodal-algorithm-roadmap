# GUI Agent：屏幕理解、GUI Grounding 与长程操作 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\05-3d-embodied-agent\40-gui-agent\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：34.83s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda image_size=32 renderer=pil
train images=(1536, 3, 32, 32) instructions=(1536, 4) eval_n=256
norm=[0.25, 0.25] denorm=[320.0, 180.0]
click_tokens=['<|click|>', '<|x_500|>', '<|y_500|>'] parsed=[640.64, 360.36]
bbox IoU=0.3913 IoC=0.5625 point_in_bbox=True
continuous params= 39826 loss=0.0006 hit_rate=0.996 mean_px=1.26 median_px=1.20
grid_4     params= 41632 loss=0.0013 hit_rate=0.406 mean_px=5.29 median_px=4.24
grid_8     params= 47824 loss=0.0023 hit_rate=0.941 mean_px=2.48 median_px=1.68
grid_16    params= 72592 loss=0.0035 hit_rate=0.262 mean_px=12.34 median_px=14.31
elapsed=32.64s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
