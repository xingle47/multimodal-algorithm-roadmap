# 图像编辑与可控生成机制实验运行结果

## 运行环境

- 项目：`E:\proj\llm`
- 虚拟环境：`.venv`（复用宿主机 CUDA PyTorch）
- Python：3.13.3
- PyTorch：`2.10.0+cu130`
- 设备（默认运行）：CUDA，NVIDIA GeForce RTX 5090；强制 CPU 验证：CPU
- seed：0
- 数据：合成 2D 四模式高斯混合，中心 $(\pm1,\pm1)$，$\sigma=0.15$，类别 0–3 对应模式，null 类为索引 4
- 扩散配置：$T=50$，线性 $\beta\in[10^{-4}, 0.02]$
- 去噪器：3 层 MLP（输入 50、隐藏 128、输出 2），参数量 23,378
- 训练：1500 步，batch 256，Adam 学习率 $1\times10^{-3}$，label dropout 0.1
- 采样评估：每个类别 1000 个点，CFG 强度 $\{0, 1, 2, 4\}$
- 控制分支：冻结去噪器，300 步，batch 256，Adam 学习率 $1\times10^{-3}$，参数量 6,786，固定评估 batch 1024

## 复现命令

在仓库根目录：

```bash
.venv\Scripts\python.exe courses\electives\01-generation\27-image-editing\impl\run.py
```

## 实际输出（默认运行，自动选择 CUDA）

```text
step=0000 loss=1.1412
step=0300 loss=0.5074
step=0600 loss=0.3578
step=0900 loss=0.2590
step=1200 loss=0.2951
step=1499 loss=0.3423
device=cuda seed=0 params=23,378 num_steps=50
cfg_scale  acc    mean_target_dist  mode_counts
     0.0  0.2520  1.7539  [1029, 935, 1009, 1027]
     1.0  1.0000  0.1907  [1000, 1000, 1000, 1000]
     2.0  1.0000  0.1054  [1000, 1000, 1000, 1000]
     4.0  1.0000  0.0656  [1000, 1000, 1000, 1000]
zero_conv_init_max_abs_correction=0.000000
control_before_mse=0.5432
control_step=0000 loss=0.5550
control_step=0100 loss=0.1323
control_step=0200 loss=0.0382
control_step=0299 loss=0.0152
control_branch_params=6,786
control_after_mse=0.0151
zero_conv_weight_abs_sum=12.6249
mse_reduction=0.9722
elapsed_sec=23.00
```

## CPU 验证（强制隐藏 CUDA）

本机有 CUDA，默认运行会选 GPU。为了确认“无 GPU 也能在 60 秒内跑完”，用下面的命令把 `torch.cuda.is_available` 临时置为 `False` 并运行同一份 `main()`：

```bash
.venv\Scripts\python.exe -c "import sys, torch; sys.path.insert(0, 'courses/electives/01-generation/27-image-editing/impl'); import run; torch.cuda.is_available = lambda: False; run.main()"
```

实际输出：

```text
step=0000 loss=0.9791
step=0300 loss=0.3708
step=0600 loss=0.3326
step=0900 loss=0.3305
step=1200 loss=0.3869
step=1499 loss=0.3232
device=cpu seed=0 params=23,378 num_steps=50
cfg_scale  acc    mean_target_dist  mode_counts
     0.0  0.2577  1.7676  [1087, 1035, 1004, 874]
     1.0  1.0000  0.1844  [1000, 1000, 1000, 1000]
     2.0  1.0000  0.1081  [1000, 1000, 1000, 1000]
     4.0  1.0000  0.0678  [1000, 1000, 1000, 1000]
zero_conv_init_max_abs_correction=0.000000
control_before_mse=0.5612
control_step=0000 loss=0.5296
control_step=0100 loss=0.1636
control_step=0200 loss=0.0358
control_step=0299 loss=0.0148
control_branch_params=6,786
control_after_mse=0.0222
zero_conv_weight_abs_sum=11.9693
mse_reduction=0.9604
elapsed_sec=9.88
```

CPU 运行内部计时 9.88 秒，小于 60 秒。CUDA 与 CPU 的损失略有不同，是因为两种设备的高斯随机数序列不同；同一设备、同 seed 重跑结果一致（本机 CUDA 重复运行两次，除 `elapsed_sec` 外的数值相同）。

## 验证了什么

- 前向加噪与 epsilon 回归能训练：训练损失从 1.1412 降到约 0.34（CUDA），模型参数 23,378。
- 无条件采样（CFG 强度 0）时，四个模式的计数接近均匀（`[1029, 935, 1009, 1027]`），条件准确率 0.2520，接近随机 $1/4$，说明无条件分支学到了混合分布。
- 条件采样（强度 1）时，每个类别的 1000 个点全部落在目标模式，条件准确率 1.0000；这验证了“条件标签确实改变了生成分布”。
- CFG 强度从 1 增至 4 时，到目标中心的平均距离从 0.1907 降到 0.0656，条件准确率始终为 1.0。说明强引导把样本收得更紧，用类内多样性换取更强的条件一致性。
- 零卷积初始残差的最大绝对值为 0.000000，说明冻结底座加控制分支在初始化时严格等于底座。
- 控制分支训练后，固定评估集上的预测误差从 0.5432 降到 0.0151，下降 97.22%；零卷积权重绝对值之和从 0 变为 12.6249，说明零卷积不是“冻结为零”，而是在训练中逐渐获得非零权重。
- 两种设备上结论方向一致；CPU 端 9.88 秒完成，满足课程对 CPU 时间的约束。

## 局限

1. 这是 2D 离散类别条件实验，没有图像、文本、空间控制图或 U-Net；控制分支是独立 MLP，不是 ControlNet 的“复制 12 个编码块 + 1 个中间块 + 13 条零卷积连接”。此外，已训练的去噪器既当“底座”又当“条件目标”，控制分支拟合的是同一模型的条件预测与无条件预测之差，而不是独立训练的 ControlNet 与冻结底座之间的关系。因此它只验证条件去噪、CFG 和零卷积初始化的机制，不能代表 ControlNet 的图像质量或空间控制能力。
2. 四模式高斯混合过于容易，条件准确率在 $s\ge1$ 时很快饱和；CFG 对多样性的影响只能通过“到目标中心距离”间接观察，没有 FID、CLIP 分数或用户研究。合成数据、模型规模与训练步数都与论文不可比，不能把本实验指标当作论文结果。
