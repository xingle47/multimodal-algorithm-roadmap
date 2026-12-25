# 视频生成与世界模型 最小实现运行结果

## 运行环境

- 项目：`E:\\proj\\llm`
- 虚拟环境：`.venv`
- Python：3.13.3
- PyTorch：`2.10.0+cu130`
- 设备：**CPU**（用 `CUDA_VISIBLE_DEVICES=""` 强制；机器同时有 RTX 5090，默认命令会自动选择 CUDA）
- 数据：代码内生成的合成运动亮斑视频，**不下载真实视频或权重**
- 任务：在合成视频上比较“逐帧独立扩散去噪”与“时空联合去噪”
- 配置：`frames=8, size=12, channels=16, blocks=2, time_dim=64, steps=300, batch=16, lr=2e-3, diffusion_steps=100`
- 参数量：逐帧模型 22,225；时空模型 24,495
- 随机种子：全局 seed 2024；验证噪声固定 seed 777；重建噪声固定 seed 888

## 复现命令

CPU 复核（本文件“实际输出”对应的命令）：

```bash
CUDA_VISIBLE_DEVICES="" .venv\\Scripts\\python.exe courses\\electives\\03-video\\38-video-generation\\impl\\run.py
```

默认命令（有可见 CUDA 时会自动使用 GPU）：

```bash
.venv\\Scripts\\python.exe courses\\electives\\03-video\\38-video-generation\\impl\\run.py
```

## 实际输出

```text
device=cpu seed=2024
train_videos=(512, 1, 8, 12, 12) val_videos=(64, 1, 8, 12, 12)
config={'channels': 16, 'blocks': 2, 'time_dim': 64, 'frames': 8, 'steps': 300, 'batch_size': 16, 'lr': 0.002}
[independent] training
  step=000 loss=1.1839
  step=050 loss=0.0942
  step=100 loss=0.0510
  step=150 loss=0.0433
  step=200 loss=0.0409
  step=250 loss=0.0324
  step=299 loss=0.0378
[temporal] training
  step=000 loss=1.1231
  step=050 loss=0.0931
  step=100 loss=0.0506
  step=150 loss=0.0375
  step=200 loss=0.0331
  step=250 loss=0.0301
  step=299 loss=0.0301
params independent=22,225 temporal=24,495
train_time_seconds=10.76
loss first/last20 independent=1.1839/0.0368 temporal=1.1231/0.0306
denoising (x0 prediction) on validation videos:
  t |   ind MSE  ind PSNR  ind tMAE |   tmp MSE  tmp PSNR  tmp tMAE
 10 |   0.00153    34.179    0.0356 |   0.00153    34.181    0.0338
 30 |   0.01025    25.913    0.0867 |   0.00858    26.688    0.0769
 50 |   0.04177    19.812    0.1603 |   0.02873    21.437    0.1276
 70 |   0.10804    15.685    0.2634 |   0.07781    17.110    0.2153
mean independent/temporal: MSE=0.04040/0.02916 PSNR=23.897/24.854 tMAE=0.1365/0.1134
DDIM reconstruction from t=50 (25 steps):
independent MSE=0.03075 PSNR=21.142 tMAE=0.1344
temporal    MSE=0.02160 PSNR=22.677 tMAE=0.1094
```

本次 CPU 运行的 `train_time_seconds=10.76`，整条命令 wall-clock 约 14 秒。该数值会随机器负载波动；代码不访问网络，也不读取外部数据。

### 默认设备（CUDA）复核

在本机不加 `CUDA_VISIBLE_DEVICES` 时，程序自动选择 CUDA（RTX 5090），输出形状、loss 和指标与 CPU 版本接近但不完全相同（CUDA 与 CPU 的浮点归约顺序不同）。该次运行的关键数值为：

- `device=cuda`，`params independent=22,225 temporal=24,495`
- `train_time_seconds=21.16`，wall-clock 约 23.7 秒
- 去噪指标均值：逐帧 `MSE=0.04007 PSNR=24.018 tMAE=0.1374`；时空 `MSE=0.03309 PSNR=24.353 tMAE=0.1131`
- 从 $t=50$ 的 DDIM 重建：逐帧 `MSE=0.03056 PSNR=21.169 tMAE=0.1377`；时空 `MSE=0.02038 PSNR=22.929 tMAE=0.0971`
- 在非常低的噪声（$t=10$）下，时空模型在该次 CUDA 运行中略差于逐帧模型（`MSE=0.00161` 对 `0.00142`）；差异很小，且方向会随设备与优化轨迹变化。主要优势出现在 $t=30,50,70$ 和完整重建。

## 指标与结果说明

- **MSE**：预测的干净视频与真实验证视频的像素均方误差，越低越好。
- **PSNR**：按数据范围 $[-1,1]$（峰值 2）计算的峰值信噪比，越高越好。
- **tMAE**：相邻帧差分与真实帧差分的平均绝对误差，越低表示运动越接近真实；它不是感知质量指标。
- **DDIM 重建**：从验证视频加噪到 $t=50$，再用 25 步确定性 DDIM 回到 $t=0$，比较最终像素。
- 在 $t=30,50,70$ 三个噪声水平上，时空联合模型的 MSE 都低于逐帧模型、PSNR 都高于逐帧模型；tMAE 也更低。$t=10$ 时两者几乎持平；完整 DDIM 重建的 MSE 从 0.03075 降到 0.02160。
- 逐帧模型不是“完全学不会”：它在低噪声（$t=10$）下也能得到不错的结果，因为单帧本身已经提供了足够的亮斑位置信息；随着噪声升高、需要跨帧推断，联合模型的优势更明显。
- 这两个模型都是教学级小模型：逐帧 22,225 参数、时空 24,495 参数，各训练 300 步。不能把上述指标当作论文的 FVD/IS 或 PSNR。

## 局限

1. **数据与任务过于简单**：只有匀速运动的单亮斑，没有相机运动、遮挡、多物体交互和镜头切换；结论不能直接外推到真实视频。
2. **不是完整 VDM 复现**：没有因子化 3D U-Net 的空间下采样/上采样、图像—视频联合训练、文本条件、分类器无关引导、重建引导采样和 FVD 评测；评估的是去噪与从 $t=50$ 的重建，不是从纯噪声生成视频。
3. **数值依赖设备与负载**：CPU 与 CUDA 的浮点结果略有差异，wall-clock 也随系统负载变化；不同机器上重复运行时指标应在同一数量级而非逐位相同。
