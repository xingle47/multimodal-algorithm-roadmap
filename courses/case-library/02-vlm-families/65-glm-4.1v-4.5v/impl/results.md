# GLM-4.1V RLCS 运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`PolicyNet(d_model=64)`，57,162 参数
- 监督 warmup：5 epochs
- RLCS：4 个阶段，每阶段 50 steps，group_size=4，entropy_coef=0.01；KL 系数 0.1

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\case-library\02-vlm-families\65-glm-4.1v-4.5v\impl\run.py
```

## 实际输出

```text
device=cuda params=57,162
stage=1 supervised warmup
epoch=1 test_acc=0.2461
epoch=2 test_acc=0.3184
epoch=3 test_acc=0.3438
epoch=4 test_acc=0.3457
epoch=5 test_acc=0.3379
class_order=automobile,dog,ship,truck,airplane,frog,bird,deer,horse,cat
class_loss=0.890,1.181,1.305,1.640,1.662,1.676,1.774,1.812,1.826,2.087
stage=2 RLCS online RL
curriculum_stage=1 active_classes=[1, 5, 8, 9]
curriculum_stage=1 reward=0.4219 test_acc=0.2461
curriculum_stage=2 active_classes=[1, 5, 8, 9, 0, 6]
curriculum_stage=2 reward=0.5234 test_acc=0.3379
curriculum_stage=3 active_classes=[1, 5, 8, 9, 0, 6, 2, 4]
curriculum_stage=3 reward=0.3984 test_acc=0.3594
curriculum_stage=4 active_classes=[1, 5, 8, 9, 0, 6, 2, 4, 7, 3]
curriculum_stage=4 reward=0.2734 test_acc=0.3789
final test_acc=0.3789 elapsed=0.97s
```

## 验证了什么

- 可以用监督模型的类别平均 loss 自动排出一个 easy→hard 的课程。
- 4 个 curriculum stage 逐步从 4 个类扩展到 10 个类。
- RLCS 后最终 test accuracy 37.89%，高于监督 warmup 后的 33.79%。
- 组内 normalized advantage、entropy bonus 和 KL reference 都参与了训练。
