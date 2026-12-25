# Molmo pointing head 运行结果

## 运行环境

- PyTorch 2.10.0+cu130，RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 目标：每张图最亮 10% 像素的归一化质心
- 训练：8 epochs，batch=64，AdamW lr=2e-3

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\03-methods\75-molmo\impl\run.py
```

## 实际输出（关键结果）

```text
device=cuda target_mean=(0.497,0.440) target_std=(0.145,0.220)
RESULT mode=reg grid=16 params=56,642 norm_error=0.1205 pixel_error=3.86 elapsed=16.00s
RESULT mode=grid grid=16 params=73,152 norm_error=0.2024 pixel_error=6.48 elapsed=0.65s
```

完整日志保存在 `courses/case-library/03-methods/75-molmo/impl/last_run.log`。

## 验证了什么

- regression 模式最终归一化误差 0.1205（3.86 像素）；
- grid 模式（16×16）归一化误差 0.2024（6.48 像素）；
- 回归头优于离散网格头，且参数更少；
- 伪点来自亮度质心，只用于验证 pointing 接口和坐标监督。
