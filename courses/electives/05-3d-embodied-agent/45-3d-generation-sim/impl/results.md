# DreamFusion toy 实验运行结果

## 运行环境

- 项目：`E:\proj\llm`
- 虚拟环境：`.venv`
- Python：3.13.3
- PyTorch：`2.10.0+cu130`
- 默认运行设备：CUDA（本机 RTX 5090）
- CPU-only 验证：`CUDA_VISIBLE_DEVICES=-1`，确认 `device=cpu`
- 随机种子：`seed=2023`
- 实验规模：128 点、24×24 图像、48 个训练视角、12 个评估视角、100 个噪声步、48 个 GMM 先验模态
- 参数量/先验：点云 384 个可学习浮点数；GMM 先验 $48\times1728$ 个浮点数（不是神经网络参数）
- 依赖：只有 `torch` 和 Python 标准库；不访问网络、不下载数据或权重

## 复现命令

```bash
.venv/Scripts/python.exe courses/electives/05-3d-embodied-agent/45-3d-generation-sim/impl/run.py
```

## 默认设备实际输出（CUDA）

```text
device=cuda seed=2023
points=128 image=24x24 views_train=48 views_eval=12
point_params=384 prior_modes=48 prior_dim=1728 noise_steps=100 prior_std=0.05
init_average_chamfer=0.3733
[init] image_mse=0.01614 psnr=17.92dB chamfer=0.3733
[direct] step=0000 loss=0.01485
[direct] step=0050 loss=0.00288
[direct] step=0100 loss=0.00169
[direct] step=0150 loss=0.00187
[direct] step=0200 loss=0.00144
[direct] step=0249 loss=0.00172
[direct_fit] image_mse=0.00159 psnr=27.99dB chamfer=0.0723
[sds] step=0000 surrogate=0.00456
[sds] step=0100 surrogate=0.00477
[sds] step=0200 surrogate=0.00435
[sds] step=0300 surrogate=0.00371
[sds] step=0399 surrogate=0.00317
[sds_fit] image_mse=0.01008 psnr=19.96dB chamfer=0.3274
elapsed=25.3s
```

## CPU-only 复跑输出

```bash
CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe courses/electives/05-3d-embodied-agent/45-3d-generation-sim/impl/run.py
```

```text
device=cpu seed=2023
points=128 image=24x24 views_train=48 views_eval=12
point_params=384 prior_modes=48 prior_dim=1728 noise_steps=100 prior_std=0.05
init_average_chamfer=0.3733
[init] image_mse=0.01614 psnr=17.92dB chamfer=0.3733
[direct] step=0000 loss=0.01609
[direct] step=0050 loss=0.00252
[direct] step=0100 loss=0.00176
[direct] step=0150 loss=0.00157
[direct] step=0200 loss=0.00136
[direct] step=0249 loss=0.00107
[direct_fit] image_mse=0.00136 psnr=28.66dB chamfer=0.0737
[sds] step=0000 surrogate=0.00382
[sds] step=0100 surrogate=0.00255
[sds] step=0200 surrogate=0.00412
[sds] step=0300 surrogate=0.00369
[sds] step=0399 surrogate=0.00441
[sds_fit] image_mse=0.00978 psnr=20.10dB chamfer=0.3317
elapsed=10.6s
```

## 结果汇总

| 阶段 | 设备 | eval image_mse | PSNR | Chamfer |
|---|---|---:|---:|---:|
| 初始单位球 | CUDA | 0.01614 | 17.92 dB | 0.3733 |
| 直接图像监督（250 steps） | CUDA | 0.00159 | 27.99 dB | 0.0723 |
| toy SDS（GMM 先验，400 steps） | CUDA | 0.01008 | 19.96 dB | 0.3274 |
| 直接图像监督（250 steps） | CPU | 0.00136 | 28.66 dB | 0.0737 |
| toy SDS（GMM 先验，400 steps） | CPU | 0.00978 | 20.10 dB | 0.3317 |

## 验证了什么

- 可微点云渲染器可以正常反向传播：直接图像监督把 Chamfer 从 0.3733 降到约 0.07，把评估视角 PSNR 从 17.92 dB 提到约 28 dB，说明相机旋转、投影、splat、颜色与 alpha 组成的渲染链路梯度正确。
- toy SDS 在不直接比较目标像素的情况下，仍然把 Chamfer 从 0.3733 降到约 0.33，把评估图像 MSE 从 0.01614 降到约 0.0098，说明 score 残差形式的方向可以经可微渲染器转化为三维几何更新。
- SDS 明显弱于直接监督，符合本次 toy 的预期：先验只有 48 个离散训练视角、没有文本条件、没有 CFG、没有光照/法线正则，且点云本身缺少表面约束。这个差距不是实现错误，而是实验边界的一部分。
- CPU-only 运行 10.6 秒，满足 CPU 友好、单次 <60 秒的要求；CUDA 运行 25.3 秒。两者数值略有差异，来自不同设备上的随机数流和浮点归约顺序。

## 局限

1. **先验使用了目标视角，不是 text-to-3D。** GMM 的均值直接来自目标物体的 48 张训练视角图，相当于一个带目标信息的强 toy 先验。它验证的是 SDS 的梯度形式，不能证明“仅凭文本就能生成三维”。真正的 DreamFusion 使用从未见过目标物体的冻结 Imagen，并且每个文本提示都要独立优化一个 NeRF。
2. **表示与训练配方被大幅简化。** 本实验是 128 点的显式点云、正交投影和 24×24 图像，不含 NeRF 体渲染、mip-NeRF 360 背景、albedo/光照分离、view-dependent prompting、textureless 监督、CFG、正则化和 marching cubes 网格导出；评估用的是代理图像指标与 Chamfer，不是论文的 CLIP R-Precision、人类偏好或真实三维资产质量。不能把本实验数字与论文结果相提并论，也没有验证生成资产是否能用于具身仿真的碰撞、抓取或 sim-to-real 迁移。
