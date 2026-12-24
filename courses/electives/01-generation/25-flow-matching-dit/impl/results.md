# Flow Matching、Rectified Flow 与 DiT · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\01-generation\25-flow-matching-dit\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：25.35s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda seed=0
data: two_moons=(4096, 2)
train time_mode=uniform steps=1200 loss_last100=1.02522 time=18.32s params=37762
uniform euler steps=01 nn_dist=0.216 near=0.163 time=0.001s
uniform euler steps=10 nn_dist=0.091 near=0.772 time=0.003s
uniform euler steps=50 nn_dist=0.094 near=0.765 time=0.018s
uniform heun steps=01 nn_dist=0.129 near=0.663 time=0.001s
uniform heun steps=10 nn_dist=0.096 near=0.758 time=0.007s
uniform heun steps=50 nn_dist=0.095 near=0.760 time=0.040s
train time_mode=logit_normal steps=1200 loss_last100=1.10895 time=3.43s params=37762
logit_normal euler steps=01 nn_dist=0.110 near=0.656 time=0.000s
logit_normal euler steps=10 nn_dist=0.096 near=0.732 time=0.004s
logit_normal euler steps=50 nn_dist=0.095 near=0.750 time=0.024s
logit_normal heun steps=01 nn_dist=0.129 near=0.630 time=0.001s
logit_normal heun steps=10 nn_dist=0.095 near=0.750 time=0.008s
logit_normal heun steps=50 nn_dist=0.095 near=0.751 time=0.045s
dit shapes: images=(4, 3, 16, 16) tokens=(4, 16, 48) out=(4, 3, 16, 16) params=80640
dit adaLN-Zero init: max|ada.weight|=0.0000
dit grad step0: image=0.0255 patch=0.3301 attn=0.0000 ada=0.0156 head=0.3755
dit after step: max|ada.weight|=1.00e-02 attn_grad=3.87e-03
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
