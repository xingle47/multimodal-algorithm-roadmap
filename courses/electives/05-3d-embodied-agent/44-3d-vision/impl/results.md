# 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\05-3d-embodied-agent\44-3d-vision\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：21.05s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda views=6 image=16x16 rays=(1536, 3) samples=48
nerf params=10884
nerf loss 0.1707->0.0046
render shape=(16, 16, 3) mse=0.0135 psnr=18.70dB
pointcloud train=(400, 64, 3) test=(200, 64, 3)
pool=max     params=4546 acc=1.000 acc_permuted=1.000 loss=0.689->0.034
pool=mean    params=4546 acc=1.000 acc_permuted=1.000 loss=0.690->0.134
pool=flatten params=24962 acc=0.505 acc_permuted=0.520 loss=0.705->0.053
permutation_error max=0.00e+00 mean=1.19e-07 flatten=4.29e+00
elapsed=18.87s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
