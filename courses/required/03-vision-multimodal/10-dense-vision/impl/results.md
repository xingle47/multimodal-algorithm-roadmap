# DETR 集合预测最小实现运行结果

## 运行环境

- 项目：`E:\proj\llm`
- 虚拟环境：`.venv`
- Python：3.13.3
- PyTorch：`2.10.0+cu130`
- 设备：
  - 主记录：CPU（使用 `CUDA_VISIBLE_DEVICES=-1` 强制选择 CPU，验证 60 秒要求）
  - 补充：自动选择 CUDA（RTX 5090），用于确认真实默认路径也能跑通
- 数据：现场合成的 $32\times32$ RGB 图，1–3 个彩色矩形，3 类；不下载数据或权重
- 任务：DETR 风格集合预测（检测）
- 配置：`B=24, steps=600, queries=6, d_model=64, heads=4, enc_layers=2, dec_layers=2, aux_weight=0.5, lr=1e-3, seed=1234`
- 参数规模：233,992（CNN backbone + 2 层 encoder + 2 层 decoder + 6 个 object queries）

## 复现命令

从仓库根目录执行。自动选择设备：

```bash
.venv\\Scripts\\python.exe courses\\required\\03-vision-multimodal\\10-dense-vision\\impl\\run.py
```

强制 CPU（Windows Git Bash 写法；CMD 下用 `set CUDA_VISIBLE_DEVICES=-1`）：

```bash
CUDA_VISIBLE_DEVICES=-1 .venv\\Scripts\\python.exe courses\\required\\03-vision-multimodal\\10-dense-vision\\impl\\run.py
```

## 实际输出：CPU（主记录）

```text
device=cpu
params=233,992 train_steps=600 batch_size=24 seed=1234
data: synthetic 32x32 RGB images, 1-3 colored rectangles, 3 classes
images=(24, 3, 32, 32) encoder_tokens=16 queries=6
logits=(24, 6, 4) boxes=(24, 6, 4) aux_layers=1
step=000 loss=7.2583 ce=1.2163 l1=0.2743 giou=1.1271
step=049 loss=3.8354 ce=1.0101 l1=0.0502 giou=0.6384
step=099 loss=3.6598 ce=0.7687 l1=0.0525 giou=0.6967
step=149 loss=3.5137 ce=0.6333 l1=0.0576 giou=0.7080
step=199 loss=3.5055 ce=0.5706 l1=0.0556 giou=0.7504
step=249 loss=2.6064 ce=0.3406 l1=0.0415 giou=0.5985
step=299 loss=2.4284 ce=0.1942 l1=0.0445 giou=0.5972
step=349 loss=1.5164 ce=0.1245 l1=0.0256 giou=0.3779
step=399 loss=1.7389 ce=0.1526 l1=0.0292 giou=0.4256
step=449 loss=1.5312 ce=0.1146 l1=0.0267 giou=0.3904
step=499 loss=1.4888 ce=0.0415 l1=0.0296 giou=0.3995
step=549 loss=1.5946 ce=0.2508 l1=0.0262 giou=0.3659
step=599 loss=1.2798 ce=0.0310 l1=0.0230 giou=0.3484
train_elapsed=16.8s
--- eval: Hungarian matching ---
mean_iou=0.6995 mean_l1=0.0890 class_acc=0.9725
precision@0.5=0.9382 recall@0.5=0.9529 tp=243 gt=255 pred_positive=259
--- eval: index matching (baseline) ---
mean_iou=0.1342 mean_l1=0.5894 class_acc=0.2431
total_elapsed=16.8s
```

## 实际输出：自动选择 CUDA 的复跑

```text
device=cuda
params=233,992 train_steps=600 batch_size=24 seed=1234
data: synthetic 32x32 RGB images, 1-3 colored rectangles, 3 classes
images=(24, 3, 32, 32) encoder_tokens=16 queries=6
logits=(24, 6, 4) boxes=(24, 6, 4) aux_layers=1
step=000 loss=7.2583 ce=1.2163 l1=0.2743 giou=1.1271
step=049 loss=3.7858 ce=1.0079 l1=0.0479 giou=0.6309
step=099 loss=3.6325 ce=0.7515 l1=0.0519 giou=0.6982
step=149 loss=3.5215 ce=0.6548 l1=0.0557 giou=0.7048
step=199 loss=3.5382 ce=0.6083 l1=0.0566 giou=0.7424
step=249 loss=2.9108 ce=0.5775 l1=0.0408 giou=0.5809
step=299 loss=2.4758 ce=0.4985 l1=0.0388 giou=0.4851
step=349 loss=1.7765 ce=0.2588 l1=0.0262 giou=0.3929
step=399 loss=2.0201 ce=0.3149 l1=0.0294 giou=0.4468
step=449 loss=1.5553 ce=0.1300 l1=0.0273 giou=0.3823
step=499 loss=1.4703 ce=0.0777 l1=0.0274 giou=0.3833
step=549 loss=1.1771 ce=0.0541 l1=0.0215 giou=0.3039
step=599 loss=1.5527 ce=0.1627 l1=0.0261 giou=0.3709
train_elapsed=49.3s
--- eval: Hungarian matching ---
mean_iou=0.6979 mean_l1=0.0904 class_acc=0.9961
precision@0.5=0.8350 recall@0.5=0.9725 tp=248 gt=255 pred_positive=297
--- eval: index matching (baseline) ---
mean_iou=0.1368 mean_l1=0.6109 class_acc=0.2627
total_elapsed=49.5s
```

两次运行的指标略有差异（CPU 与 CUDA 的浮点运算顺序不同），属于正常现象；都表明同一套机制在学习。CPU 和 GPU 路径都在 60 秒内完成。

## 指标含义

- `mean_iou`：匈牙利匹配得到的 GT–预测配对上的平均 IoU。
- `mean_l1`：匹配对在归一化 $(c_x,c_y,w,h)$ 四个坐标上的绝对误差之和，再对匹配对取平均；不是像素误差。
- `class_acc`：匹配对中预测类别（argmax）等于 GT 类别的比例。
- `precision@0.5` / `recall@0.5`：IoU $\ge 0.5$ 且类别正确才算真正例；`pred_positive` 是 argmax 不等于 no-object 的 query 数，`gt` 是 GT 总数。
- `index matching (baseline)`：在评估时不用匈牙利匹配，直接把目标 $g$ 配给 query $g$（$g=0,1,2$），其余指标相同，用来对照“匹配”本身的作用。
- 训练日志里的 `ce/l1/giou` 是最终解码器层的三个损失分量；`loss` 还包含辅助层（权重 0.5）的贡献。

## 验证了什么

- 输入形状 $(24,3,32,32)$ 经 backbone 变为 16 个 64 维 token，6 个 object queries 经过 2 层 encoder 与 2 层 decoder 输出 $(24,6,4)$ 的分类 logits 和 $(24,6,4)$ 的框。
- 总训练损失从 7.2583 降到末段的约 1.2–1.8（中途有波动）；最终层的分类、L1、GIoU 分量都下降。
- 匈牙利匹配下平均 IoU 约 0.70、匹配 L1 误差约 0.089、类别准确率约 0.97，IoU 0.5 的 precision/recall 约 0.94/0.95；预测为正类别的 query 数（259）非常接近 GT 总数（255）。
- 对照的按索引匹配平均 IoU 只有约 0.13–0.14、匹配 L1 约 0.59–0.61、类别准确率约 0.24–0.26。说明集合预测的关键在于训练时的代价驱动匹配，而不是靠 query 的固定顺序。
- 600 步训练在 CPU 上约 16.8 秒，在自动选择的 CUDA 路径上约 49.5 秒。

## 局限

1. 这是极小的合成数据实验：图像只有 $32\times32$，只有 3 类纯色矩形，物体由 $3\times3$ 网格里的不重叠位置采样，远不能代表 COCO 的尺度、遮挡、类别和背景多样性；这里的 IoU/精度数字不能与论文的 AP 对比。
2. 只实现了 DETR 的检测分支。语义/实例分割、深度、姿态和光流只在本课讲义中做概念性讲解，没有对应的损失或指标实验；此外没有实现原论文的多尺度特征、ResNet-50 backbone、2D 正弦位置编码、100 个 query 和数百 epoch 的训练日程。
3. 按索引匹配对照只是评估时的替代配对方式，并不是“去掉匹配、重新训练一个检测器”的消融；要得出更严格的“匹配带来多少收益”的结论，应分别训练两种目标函数。
