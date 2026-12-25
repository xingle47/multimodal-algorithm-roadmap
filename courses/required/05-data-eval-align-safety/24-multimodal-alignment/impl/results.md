# 多模态对齐与偏好优化：RLHF、DPO、GRPO · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\required\05-data-eval-align\24-multimodal-alignment\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：23.23s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
dpo_step=000 loss=0.3352 reward_margin=0.9550
dpo_step=040 loss=0.0203 reward_margin=4.0910
dpo_step=080 loss=0.0056 reward_margin=5.4781
dpo_step=120 loss=0.0037 reward_margin=5.8539
dpo_step=159 loss=0.0030 reward_margin=6.0569
device=cuda vocab=14 params=22142
warm_start_accuracy=1.0000 reference_accuracy=0.2383 kl=1.3906
dpo_accuracy=1.0000 reference_accuracy=0.2383 kl=1.3985
preference_accuracy=1.0000 chosen_minus_rejected_logprob=66.8449
last_dpo_loss=0.0030 last_reward_margin=6.0569
note=合成颜色图、4个等长候选词；指标仅用于验证 DPO 机制，不代表真实 VLM 对齐效果
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
