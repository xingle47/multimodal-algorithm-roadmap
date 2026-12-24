# 基础诊断（数学·PyTorch·评测） · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\01-basic-diagnostics\01-p0-diagnostic\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：18.44s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda torch=2.10.0+cu130 seed=0
gradcheck_softmax_row_sum_max_err=1.110e-16
gradcheck_softmax_ce_grad_max_err=1.388e-17
gradcheck_linear_loss_abs_err=0.000e+00
gradcheck_linear_dw_max_err=2.776e-17
gradcheck_linear_db_max_err=0.000e+00
lr_0.1 first=0.6885 best=0.1855 last=0.1855 train=0.1852 val=0.1919 diverged_at=-1
lr_0.0001 first=0.6885 best=0.6839 last=0.6839 train=0.6839 val=0.6836 diverged_at=-1
lr_1000 first=0.6885 best=0.1670 last=0.1892 train=0.1992 val=0.4743 diverged_at=-1
leakage clean_val=0.1919 leaked_val=0.2053 gap=0.0135
bootstrap_mean=1.0249
bootstrap_ci_low=0.7288
bootstrap_ci_high=1.3319
bootstrap_mean_inside_ci=1.0000
bootstrap_width_n20=0.9497
bootstrap_width_n200=0.2878
bootstrap_coverage=0.9050
memory_7b_bf16_weights_gb=14.00
memory_llama7b_kv_4k_gib=2.000
memory_llama7b_kv_8k_gib=4.000
elapsed_sec=16.445

[stderr]
E:\proj\llm\courses\required\01-basic-diagnostics\01-p0-diagnostic\impl\run.py:48: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at C:\actions-runner\_work\pytorch\pytorch\pytorch\torch\csrc\autograd\generated\python_variable_methods.cpp:837.)
  weight_error = float((manual_gw - weight.grad).abs().max())  # dW 误差
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
