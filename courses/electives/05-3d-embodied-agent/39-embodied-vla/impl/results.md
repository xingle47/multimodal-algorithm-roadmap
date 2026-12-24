# 具身智能与 VLA：RT-1/RT-2、OpenVLA、Diffusion Policy · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\05-3d-embodied-agent\39-embodied-vla\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：31.65s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda horizon=8 action_scale=2.0
train images=(2048, 1, 16, 16) delta=(2048, 2) eval_n=256
cont_h1     params= 27234 loss=0.00389 first_mse_world=0.000915 final_dist=0.1070 success=0.789
cont_h4     params= 28008 loss=0.00036 first_mse_world=0.001692 final_dist=0.1167 success=0.707
cont_h8     params= 29040 loss=0.00001 first_mse_world=0.000033 final_dist=0.0550 success=0.992
disc_h1_b8  params= 29040 loss=0.46989 first_mse_world=0.001078 final_dist=0.5029 success=0.355 token_acc=0.885
disc_h1_b32 params= 35232 loss=1.69629 first_mse_world=0.000480 final_dist=0.4492 success=0.246 token_acc=0.369
disc_h1_b128 params= 60000 loss=3.25531 first_mse_world=0.001018 final_dist=0.5084 success=0.047 token_acc=0.068
disc_h8_b32 params= 93024 loss=1.66456 first_mse_world=0.000202 final_dist=0.1205 success=0.727 token_acc=0.323
diffusion   params= 34832 loss=0.0390 action_mse_world=0.006020 final_dist=0.2809 success=0.180
elapsed=29.48s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
