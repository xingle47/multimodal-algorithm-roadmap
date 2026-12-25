# DETR 最小实现：用集合预测做目标检测

> 先读本文件，再看 [core.py](core.py) 的逐行注释，最后运行 [run.py](run.py)。
> 本课不训练 COCO 检测器，而是在合成小图上实现 DETR 的核心机制：**object queries、Transformer 解码器、匈牙利二分匹配和集合损失**。

## 1. 一句话理解

给模型 6 个可学习的 object queries，让每个 query 自己决定负责图中的哪个物体；训练时用匈牙利匹配把预测和 GT 一对一配对，再用分类损失和框损失训练一个端到端的检测器，推理时不再需要 NMS。

## 2. 论文/方法是什么

原始论文 *End-to-End Object Detection with Transformers*（DETR）把目标检测写成直接集合预测：模型固定输出 $N$ 个预测，训练时在预测和真值之间求最小代价的二分匹配，匹配上的预测做类别交叉熵与框回归，未匹配的预测目标为 no-object。核心组件是：

1. CNN backbone 提取图像特征；
2. Transformer 编码器做全局建模；
3. 一组 object queries 通过 Transformer 解码器同时预测所有物体；
4. 二分匹配 + Hungarian 集合损失，取代 anchor 分配和 NMS。

本实现只保留检测分支，不包含原论文的 COCO 数据和 ResNet-50 backbone。

## 3. 为什么这样设计

### 3.1 为什么检测要写成集合预测

一张图里物体的数量可变、顺序没有意义。若直接按 GT 顺序让第 $i$ 个预测回归第 $i$ 个框，网络要额外学习一个无意义的顺序，且训练早期匹配不稳定。DETR 的做法是让模型先输出一组无序预测，再用匈牙利匹配求“预测—GT”的最优指派：

$$
\hat{\sigma}=\arg\min_{\sigma}\sum_i \mathcal{L}_{match}(y_i,\hat y_{\sigma(i)}).
$$

匹配只对 GT 求和，所以每个 GT 恰好得到一个负责的 query，其余 query 学 no-object。

### 3.2 为什么不需要 NMS

一对一匹配使同一个物体只有一个正预测；多个 query 都靠近同一个物体时，除被匹配的那个外，其余 query 的分类目标都是 no-object。这和 anchor-based 检测器“多个正样本 + NMS 去重”不同，因此推理时不必再做 NMS。代价是正样本稀疏，训练收敛更慢。

### 3.3 为什么是 object queries + decoder

object queries 是可学习的向量，没有 anchor 的固定尺度/位置含义；它们通过解码器的自注意力彼此通信（避免重复、建议分工），通过交叉注意力读取编码器特征并对图像内容做查询。所有 query 在一次前向中并行输出，不需要自回归。

### 3.4 匹配代价与集合损失的区别

匹配代价只对 GT 计算，使用真实类别的负概率、L1 和 GIoU 代价；集合损失（Hungarian loss）对所有 query 计算分类交叉熵，并对匹配上的 query 加框损失。未匹配 query 的分类目标是 no-object，本实现用权重 0.1 降低它在损失中的影响。

## 4. 数据流与张量形状

配置：`B=24`，图像 $32\times32$，`d_model=64`，6 个 query，`Gmax=3`。

```text
images                        (24,3,32,32)
  │ TinyBackbone: 3 层 Conv(stride 2)
  ▼
features                      (24,64,4,4)
  │ flatten(2).transpose(1,2)
  ▼
tokens                        (24,16,64)
  │ + pos_embed (1,16,64)
  │ encoder × 2（self-attn + FFN）
  ▼
memory                        (24,16,64)
queries (24,6,64)  ── decoder × 2 ──> hidden (24,6,64)
  │ self-attn（query 之间） / cross-attn（query 读 memory） / FFN
  ├─ class_head: Linear(64, 4)  -> logits (24,6,4)
  └─ box_head: MLP(64→64→64→4) + sigmoid -> boxes (24,6,4)

targets: 每图 (G,), (G,4)（cxcywh 归一化）
  │ pad_batch_targets
  ▼
target_classes (24,3), target_boxes (24,3,4), target_mask (24,3)

matching_cost   (24,6,3)
  │ 每张图的 (6,G) 子矩阵跑匈牙利
  ▼
matched_queries (24,3), matched_mask (24,3)

Hungarian loss = CE(logits, targets incl. no-object)
               + 5 * L1(matched boxes)
               + 2 * (1 - GIoU(matched boxes))
```

辅助损失：解码器 2 层都会产生 `(logits, boxes)`，最终层权重 1，前一层权重 0.5。代码中 `outputs` 是长度为 2 的列表。

## 5. 核心函数与“是什么 / 为什么 / 怎么做”

### 5.1 `box_cxcywh_to_xyxy`、`box_iou`、`generalized_iou`

- **是什么**：框格式转换（中心-宽高 ↔ 左上-右下）、两两 IoU、逐对 GIoU。
- **为什么**：IoU/GIoU 需要 xyxy 坐标；L1 在归一化 cxcywh 上计算更稳定。**输入格式不能混用**：如果把 cxcywh 直接当 xyxy 算 IoU，会得到“IoU 接近 0 而 L1 很小”的错误现象。
- **怎么做**：先把宽高各取一半，构造 $x_1,y_1,x_2,y_2$；再算交集、并集、最小外接框。`generalized_iou` 返回 $\mathrm{IoU} - \frac{|C\setminus(A\cup B)|}{|C|}$。

### 5.2 `hungarian_match`

- **是什么**：在手写匈牙利算法中，对一个 $(Q,G)$ 代价矩阵（$Q\ge G$）求最小代价指派。
- **为什么**：DETR 的训练需要每个 GT 对应一个不同的预测，贪心匹配无法保证全局最优。
- **怎么做**：补齐为方阵，使用 $O(n^3)$ 的增广路实现；返回 `(query_index, target_index)` 列表。只对真实列返回结果；匈牙利匹配是不回传梯度的离散操作。

### 5.3 `pad_batch_targets`

- **是什么**：把每图不同 GT 数补成 $(B,G_{max})$，并给出 mask。
- **为什么**：batch 内每张图的目标数不同，张量化后才能一次算代价和损失。
- **怎么做**：用 0 填充类别/框，mask 标出真实位置；后续在填充位置设置很大的代价以防匹配。

### 5.4 `batch_matching_cost`

- **是什么**：一次计算整批的匹配代价 $(B,Q,G_{max})$。
- **为什么**：逐个 query/GT 用 Python 循环太慢，批量算完再交给 NumPy 匈牙利。
- **怎么做**：分类项用 `gather` 取目标类别概率的负值；框项计算 L1 与 GIoU；按 $\lambda_{class}=1,\lambda_{L1}=5,\lambda_{giou}=2$ 加权，填充列置 $10^6$。

### 5.5 `match_batch`

- **是什么**：返回每个 GT 槽位匹配到的 query 索引与 mask。
- **为什么**：匹配索引要同时供损失和评估指标使用；并保留“按索引硬配”的对照。
- **怎么做**：把代价矩阵一次性拷回 CPU，对每张图的有效列调用 `hungarian_match`，在 CPU 填好索引再搬到设备；`use_hungarian=False` 时把目标 $g$ 直接配给 query $g$。

### 5.6 `batch_set_loss` 与 `detr_set_loss`

- **是什么**：一个解码器层的集合损失，以及最终层 + 辅助层的加权总损失。
- **为什么**：类别、L1、GIoU 需要分开统计，才能看懂训练在优化什么；辅助损失帮助浅层 query 也学会类别与框。
- **怎么做**：先匹配；把所有 query 的类别目标填成 no-object，匹配上的写入真实类别；交叉熵使用 no-object 权重 0.1；只在匹配位置算 L1 和 GIoU；按 `weight_ce/weight_l1/weight_giou` 相加。`detr_set_loss` 对每层调用 `batch_set_loss`，最终层权重 1、其余 0.5。

### 5.7 `evaluate_batch`

- **是什么**：评估集合检测指标（匹配 IoU、匹配框 L1、类别准确率、precision/recall）。
- **为什么**：训练 loss 不是直观精度，需要固定测试集上的可复现指标。
- **怎么做**：用 `match_batch` 得到配对；只保留匹配对，计算 IoU（xyxy）、cxcywh L1 误差、类别是否正确；把 IoU $\ge 0.5$ 且类别正确的匹配计为真正例，同时统计预测为正类别的 query 数。`use_hungarian=False` 时使用按索引配对作为对照。

### 5.8 `TinyDETR` 与 `TinyBackbone`

- **是什么**：三层 stride-2 卷积的 backbone + 2 层 encoder + 2 层 decoder + 6 个 object queries + 分类/框头。
- **为什么**：足够小，能在 CPU 上几十秒内完成训练，又能验证完整的 DETR 数据流。
- **怎么做**：backbone 输出 $(B,64,4,4)$，展平为 16 个 token 并加可学习位置编码；编码器处理 token；query 经过每层 decoder（`nn.TransformerDecoderLayer`，pre-norm、batch-first）；每层输出都送入两个头。

## 6. 实验设置与真实结果

- 数据：现场合成 $32\times32$ RGB 图。每张图从 $3\times3$ 网格中随机选 1–3 个不重叠格子，每格放一个宽高在 $0.16$–$0.28$ 之间的矩形；颜色（红/绿/蓝）就是类别；随机灰度背景，再加 $\sigma=0.04$ 的高斯噪声。
- 模型与训练：233,992 参数；batch 24；AdamW，学习率 $10^{-3}$，weight decay $10^{-4}$；600 步；seed 1234；匹配代价权重 1/5/2；损失权重 1/5/2；no-object 权重 0.1；辅助层权重 0.5。
- 评估：固定 seed 生成 128 张测试图；用最终 decoder 层的输出；分别报告匈牙利匹配和按索引匹配两种配对方式。
- 运行时间：CPU 约 16.8 秒，自动选择的 CUDA 路径约 49.5 秒（都低于 60 秒）。
- 真实结果（CPU，seed 1234，完整输出见 [results.md](results.md)）：

| 指标 | 匈牙利匹配 | 按索引匹配（对照） |
|---|---|---|
| 平均匹配 IoU | 0.6995 | 0.1342 |
| 匹配框 L1 误差（4 个归一化坐标之和） | 0.0890 | 0.5894 |
| 匹配类别准确率 | 0.9725 | 0.2431 |
| IoU 0.5 precision / recall | 0.9382 / 0.9529 | — |
| 真正例 / GT / 正预测 query | 243 / 255 / 259 | — |

自动 CUDA 路径的结果为：IoU 0.6979、L1 0.0904、类别准确率 0.9961、precision/recall 0.8350/0.9725。CPU 与 GPU 的差异来自数值计算顺序，属于正常现象。

训练日志：总损失从 7.2583 降到末段约 1.2–1.8，期间有波动；最终层的分类、L1、GIoU 分量都下降。分类准确率很高而框 IoU 只有约 0.70，说明在 600 步的小实验里“识别颜色”比“精确框出边界”容易。

## 7. 与原论文/完整实现的差异

| 项目 | 原论文 DETR | 本实现 |
|---|---|---|
| 任务 | COCO 检测 + panoptic segmentation 扩展 | 仅合成数据上的检测 |
| 数据 | COCO 2017，约 11.8 万训练图 | 现场合成，600 个 batch，每批 24 张 |
| backbone | ResNet-50/101，ImageNet 预训练 | 三层 stride-2 卷积，从零训练 |
| 宽度/头数 | $d=256$，8 头，FFN 2048 | $d=64$，4 头，FFN 128 |
| 编码器/解码器 | 各 6 层 | 各 2 层 |
| object queries | 100 个 | 6 个 |
| 位置编码 | 2D 正弦位置编码，注入编码器/解码器 | 一个可学习 1D 表，加在编码器输入上 |
| 匹配 | 官方使用 SciPy 的线性指派 | 手写 NumPy 匈牙利算法 |
| 损失 | CE（no-object 权重 0.1）+ L1 + GIoU，逐层辅助损失 | 同样的结构；辅助层权重取 0.5 |
| 训练 | AdamW，约 300 epoch，多 GPU 数天 | 600 步，CPU 约 17 秒 / GPU 约 50 秒 |
| NMS | 不需要 | 不需要 |
| 输出规模 | 100 个预测 | 6 个预测 |

本实现没有复现论文精度，也不包含 panoptic、实例 mask、多尺度特征或图像增强。表中的“相同”只表示机制层面的对应。

## 8. 读结果时要注意什么

- `mean_l1` 是四个归一化坐标差的绝对值之和，不是像素误差；`mean_iou` 是匹配对上的平均，而不是 COCO AP。
- 这里的 precision/recall 是简化的集合检测指标：没有置信度排序，也不做逐类 AP、IoU 阈值扫描和 COCO 的匹配规则。
- “按索引匹配”只是评估时换一种配对方式，不是重新训练一个“无匹配”的模型；它不能作为严格的消融结论。
- 训练日志里的 loss 包含辅助层贡献，和 `results.md` 表格里最终层的统计口径不同。
- 只有 1–3 个物体、3 个类别、无遮挡；小物体、密集场景、类别不平衡都没有被测试。
- CPU 与 CUDA 的末位数字会有差异，这是浮点顺序不同，不是实现错误。

## 9. 读后自测

1. 为什么不能直接按 GT 的顺序让第 $i$ 个 query 回归第 $i$ 个框？匈牙利匹配解决了什么？
2. 匹配代价里的类别项与集合损失里的分类项分别是什么？为什么匹配时不使用 no-object 概率，而损失中要使用 no-object 标签？
3. 为什么 IoU/GIoU 要用 xyxy，而 L1 可以用 cxcywh？如果混用会发生什么？
4. object queries 在解码器里如何交互？自注意力与交叉注意力分别解决什么问题？
5. 为什么推理时不需要 Hungarian 匹配？为什么不需要 NMS？
6. 辅助解码损失有什么作用？如果把 `aux_weight` 改成 0 或 1，训练会怎样？
7. 把 query 数从 6 改成 2、把 no-object 权重从 0.1 改成 0.5，指标可能如何变化？为什么？
8. 如果要迁移到实例分割、深度或光流，需要新增什么输出头、损失和评估指标？

## 10. 运行命令

从仓库根目录执行：

```bash
.venv\\Scripts\\python.exe courses\\required\\03-vision-multimodal\\10-dense-vision\\impl\\run.py
```

强制 CPU（Windows Git Bash）：

```bash
CUDA_VISIBLE_DEVICES=-1 .venv\\Scripts\\python.exe courses\\required\\03-vision-multimodal\\10-dense-vision\\impl\\run.py
```

参考实现（不运行）：[reference.py](../code/reference.py)；来源说明：[SOURCES.md](../code/SOURCES.md)。

## 11. 真实任务（作品集）

本实验只是机制验证。真正写进作品集的任务是：

- 用官方 DETR 或 Hugging Face DETR 在 COCO val2017 子集上做推理和微调，用 COCO API 报告 AP、AP50、AP75、APs/APm/APl，并分析小物体、密集场景和重复框的失败案例；
- 用 DETR 的 panoptic 扩展或 Mask2Former 训练一次实例/全景分割，记录 PQ/mAP，并与“检测 + 独立 mask 分支”的基线比较；
- 有余力时，把 query 式接口迁移到深度、关键点或光流任务，报告各任务的真实指标，而不是本文件中的 toy 数字。

上面的数字来自合成数据和极小模型，不能写成论文 SOTA 或真实检测器的精度。
