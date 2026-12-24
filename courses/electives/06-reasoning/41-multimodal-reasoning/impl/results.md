# 多模态推理与测试时扩展：视觉搜索、CoT、自洽投票 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\06-reasoning\41-multimodal-reasoning\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：2.32s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cpu seed=0 scenes=100 image=(100, 64, 64) target=(100, 64, 64)
crop=32 obs_grid=16 threshold=0.45 candidates=9
calls=1 single   count_acc=0.0000 loc_acc=0.0000
calls=1 random count_acc=0.0100 loc_acc=0.2700 attention count_acc=0.1200 loc_acc=0.6200
calls=2 random count_acc=0.0900 loc_acc=0.4700 attention count_acc=0.2700 loc_acc=0.7300
calls=3 random count_acc=0.1500 loc_acc=0.6000 attention count_acc=0.6000 loc_acc=0.8900
calls=4 random count_acc=0.2700 loc_acc=0.6900 attention count_acc=0.6800 loc_acc=0.9100
calls=6 random count_acc=0.5700 loc_acc=0.8300 attention count_acc=0.8700 loc_acc=0.9700
calls=9 random count_acc=1.0000 loc_acc=1.0000 attention count_acc=1.0000 loc_acc=1.0000
verifier k=4 attention min_votes=2 count_acc=0.1600 loc_acc=0.5800
time=0.35s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
