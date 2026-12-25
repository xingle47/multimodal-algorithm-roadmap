# 10 · 视觉稠密任务：目标检测、分割、深度/姿态/光流 知识点与原理讲解

## 1. 这课解决什么问题

前面 ViT、CLIP 等课程大多把一张图压成一个向量，服务于分类、检索或图文对齐。但真实视觉系统经常要给画面中的每个位置、每个实例一个答案：目标检测要给出若干边界框和类别，语义分割要给每个像素一个类别，实例分割还要区分同一类别的不同个体，深度估计要回归每个像素到相机的距离，姿态估计要定位关键点或六自由度姿态，光流要估计相邻帧每个像素的位移。这些任务统称稠密视觉任务（dense vision tasks）：输出不再是单个标签，而是与空间结构对应的集合或张量。

难点有三类。第一是输出数量可变：一张图可能有零到几个、几十个物体，监督信号是一个无序集合，不能简单按固定顺序做逐元素回归。第二是重复与分配：如果多个预测都靠近同一个物体，传统检测器需要非极大值抑制（NMS）等后处理，端到端方法则要在训练时决定“哪个预测负责哪个真值”。第三是度量与损失：框用 IoU 衡量，像素用逐像素交叉熵，深度用尺度相关的误差，光流用端点误差。本课以 DETR（End-to-End Object Detection with Transformers）为主线，讲清如何用集合预测（set prediction）、二分匹配（bipartite matching）和 Transformer 的 object queries 把检测变成一个端到端训练问题，再由此理解这些机制在分割、深度、姿态和光流中的位置。

学完本课，应能说清 DETR 的结构和数据流，能手推匈牙利匹配与集合损失，能分辨检测、分割、深度、姿态和光流的输出形式，能读懂一个小型 DETR 实验并解释指标。

## 2. 前置知识

需要 ViT 课程的内容：图像被切成 token、自注意力、位置编码、编码器堆叠。需要自监督视觉课程的背景：特征表示如何学到局部结构和实例语义，以及为什么要区分“图像级预训练特征”和“像素/实例级下游任务”。此外，要掌握 $Q/K/V$、softmax、交叉熵、Adam 优化和反向传播。还需要一点线性代数：矩阵乘法、广播、最小化代价的指派问题。本课会从头写 IoU、GIoU、匈牙利匹配和集合损失，不要求事先学过检测框架。对分割等任务，只需知道卷积和逐像素输出。

## 3. 核心概念与公式

### 3.1 稠密任务的输出形式

- 目标检测：预测集合 $\hat{y}=\{(\hat c_i,\hat b_i)\}_{i=1}^{N}$，其中 $\hat c_i$ 是类别（含 no-object），$\hat b_i=(c_x,c_y,w,h)$ 是归一化的框。
- 语义分割：输出 $\hat{s}\in\mathbb{R}^{C\times H\times W}$，逐像素取类别，损失为像素级交叉熵。
- 实例分割：在检测的每个实例上再接 mask 分支，输出 $\hat{m}_i\in[0,1]^{H\times W}$，或把 mask 预测做成 query 的逐像素分类。
- 深度/视差：$\hat{d}\in\mathbb{R}^{H\times W}$，用 $L_1$、尺度不变损失或相对误差训练。
- 姿态：关键点热图 $\hat{H}_k\in\mathbb{R}^{h\times w}$ 或直接回归 $K$ 个点的坐标；六自由度姿态还要输出旋转与平移。
- 光流：$\hat{f}\in\mathbb{R}^{2\times H\times W}$，每个像素一个位移向量，评价指标常是端点误差（EPE）。

这些任务不都与检测共享同一个损失，但它们的共同点是：输出与空间位置绑定，且监督通常带有某种“对应关系”（框到物体、像素到类别、像素到深度、像素到位移）。DETR 选择把检测的对应关系交给代价驱动的二分匹配。

### 3.2 集合预测与二分匹配

设一张图有 $M$ 个 GT 对象 $y=\{y_i\}_{i=1}^{M}$，模型用 $N$ 个预测 $\hat{y}=\{\hat{y}_j\}_{j=1}^{N}$。因为集合没有顺序，定义损失时要对排列不变：

$$
\hat{\sigma}=\arg\min_{\sigma\in\mathfrak{S}_M}\sum_{i=1}^{M}\mathcal{L}_{match}(y_i,\hat{y}_{\sigma(i)}).
$$

其中 $\sigma$ 是把 GT 指派给不同预测的匹配，求和只对 GT 做，其余 $N-M$ 个预测不参与框回归，而在分类损失中被标为 no-object。DETR 的匹配代价是

$$
\mathcal{L}_{match}(y_i,\hat{y}_{\sigma(i)})
= -\mathbb{1}[c_i\neq\varnothing]\hat{p}_{\sigma(i)}(c_i)
+ \mathbb{1}[c_i\neq\varnothing]\mathcal{L}_{box}(b_i,\hat{b}_{\sigma(i)}).
$$

这里 $\hat p_j(c)$ 是第 $j$ 个预测对类别 $c$ 的 softmax 概率。框代价采用

$$
\mathcal{L}_{box}(b_i,\hat b_j)
=\lambda_{L1}\|b_i-\hat b_j\|_1
+\lambda_{giou}\left(1-\mathrm{GIoU}(b_i,\hat b_j)\right).
$$

论文的匹配代价不使用 no-object 概率；no-object 只出现在最终分类损失里。集合损失（Hungarian loss）为

$$
\mathcal{L}_{Hungarian}(y,\hat y)
= \sum_{i=1}^{M}
\left[
-\log \hat p_{\hat\sigma(i)}(c_i)
+\mathbb{1}[c_i\neq\varnothing]\mathcal{L}_{box}(b_i,\hat b_{\hat\sigma(i)})
\right],
$$

另外对所有未匹配的预测，分类目标设为 no-object（论文用 $eos$ 系数降权）。因此每个 GT 只被要求由一个预测负责，重复预测会被惩罚为 no-object。

### 3.3 IoU 与 GIoU

对两个框 $A,B$：

$$
\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}.
$$

IoU 只关心重叠，两个不相交的框 IoU 都是 0，梯度可能很弱。GIoU 额外引入最小外接框 $C$：

$$
\mathrm{GIoU}(A,B)=\mathrm{IoU}(A,B)-\frac{|C\setminus(A\cup B)|}{|C|}.
$$

$C$ 越松、两个框离得越远，GIoU 越负；预测与真值重合时 GIoU 为 1。这样即使不重叠，框也会被推向靠近 GT 的方向。注意计算 IoU/GIoU 时框必须是左上-右下坐标；L1 通常在归一化的中心-宽高坐标上算。

### 3.4 Object queries 与 Transformer 解码器

DETR 用 $N$ 个可学习的 object queries（论文 100 个，本课 6 个），每个 query 是一个 $d$ 维向量。解码器每层做两次注意力：query 之间的自注意力让不同 query 交换信息、避免重复；query 对编码器特征图的交叉注意力让 query 读取图像内容。第 $j$ 个 query 最终同时输出类别分布和框。

### 3.5 匈牙利算法与贪心匹配

对代价矩阵 $C\in\mathbb{R}^{N\times M}$，匈牙利算法用增广路求最小总代价的指派，复杂度约为 $O(N^2M)$（$N\ge M$ 时）。贪心匹配每次选当前最小代价，不保证全局最优，但在小规模或代价矩阵结构简单时可用。DETR 的训练每张图跑一次匈牙利算法；这个匹配是离散的，不回传梯度，梯度只通过被选中的预测框和类别走。

## 4. 模型结构 / 算法流程与数据流

```text
图像 (B,3,H0,W0) -> CNN backbone -> 特征 (B,C,H,W)
  -> 1x1 卷积 -> (B,d,H,W)
  -> flatten -> (B,HW,d) + 位置编码
  -> Transformer encoder × N_enc -> memory (B,HW,d)
object queries (Q,d) --> Transformer decoder × N_dec（自注意力、交叉注意力、FFN）
  -> 每个 query 的 hidden (B,Q,d)
  -> 分类头 (B,Q,C+1) 与框头 (B,Q,4)
```

DETR 原论文用 ResNet-50 特征，编码器/解码器各 6 层、$d=256$、8 个头、100 个 query；图像短边缩放到约 800 像素，特征图为输入尺寸的 $1/32$。自注意力的计算量随 token 数平方增长：编码器是 $O((HW)^2d)$，解码器 query 自注意力是 $O(Q^2d)$，交叉注意力是 $O(QHWd)$。因此高分辨率输入或长序列会带来显存瓶颈，这也是后续 Deformable DETR 等工作的动机。

本课 toy 流程：输入 $(B,3,32,32)$，三层 stride-2 卷积得到 $(B,64,4,4)$，flatten 为 16 个 token；编码器和解码器各 2 层，$d=64$，4 个头；6 个 query；分类头输出 $C+1=4$ 类（3 个真实类加 no-object），框头输出 4 个 sigmoid 值。代码中 `outputs` 是每层 decoder 的 `(logits, boxes)` 列表，形状分别为 $(B,Q,C+1)$ 和 $(B,Q,4)$；辅助损失让每一层都参与监督。

## 5. 训练目标与推理流程

训练时，对每张图用匹配代价矩阵做匈牙利匹配得到 $\hat\sigma$；把所有 query 的分类目标填成“匹配则真实类别、否则 no-object”；把匹配上的预测框与 GT 框按 L1 和 GIoU 回归。总损失为分类项、框项和每层辅助项的和。原论文使用 AdamW，主学习率约为 $10^{-4}$、backbone 约为 $10^{-5}$，batch 为 16，训练约 300 个 epoch，并在训练中途降低学习率；分类损失对 no-object 类使用 0.1 的权重。这些数值与训练配方用于 COCO 规模，本课 toy 不复制该规模，只验证机制：AdamW、学习率 $10^{-3}$、batch 24、600 步、每层辅助损失权重 0.5、no-object 权重 0.1、框损失权重 5 和 2。

推理时，图像前向得到 $Q$ 个 query 的类别概率与框；DETR 不需要 NMS，按类别概率筛选或取 top-k 作为输出。因为训练时一个 GT 只配一个预测，重复框会受到 no-object 监督，所以模型有抑制重复的倾向；但训练早期或困难场景仍可能产生重复，之后的 query-based 检测器会用不同策略处理。推理不做 Hungarian 匹配，因为真值未知；匹配只在训练和评估时使用。

## 6. 关键设计取舍与常见误区

第一，一对一与一对多：anchor-based 检测器一个 GT 对应多个 anchor，再用 NMS 去重；DETR 一对一匹配，从损失层去除 NMS，但每个物体只得到稀疏监督，训练收敛慢，需要更多 epoch。

第二，匹配代价不等于损失：匹配代价用负类别概率、L1、GIoU 加权，且只对 GT 求和；最终分类损失对全部 query 计算，未匹配项是 no-object。两者权重可以不同，不要混为一谈。

第三，object queries 不是 anchor：它们是学出来的向量，没有固定位置或尺度含义；每个 query 可以预测任意物体，语义在训练中形成。第四，去掉 NMS 不等于没有后处理：推理仍需阈值或 top-k 与类别选择；DETR 的去重能力来自一对一监督，而不是永远不产生重复。

第五，框格式与尺度：IoU/GIoU 必须在 xyxy 格式下算，L1 通常在归一化 cxcywh 上算；如果把 cxcywh 直接当 xyxy 喂给 IoU，会出现 IoU 接近 0 而 L1 很小的假象。本课最初就踩过这个坑，修正后 IoU 才正确。

第六，损失项与梯度：L1 对尺度敏感但缺少重叠信息；GIoU 对不重叠情况提供方向。只保留一个或权重失衡会让框退化（例如缩成小点）。框头输出要经过 sigmoid，并保证 GT 与预测在同一归一化坐标系。

第七，稠密任务不只是检测：语义分割的类别极不平衡（背景占主导），常用 ignore_index、类别权重或 Dice/focal 损失；深度预测有尺度歧义，常做尺度归一化或用相对误差；光流的遮挡区域需要掩码；姿态热图的分辨率与坐标回归的精度需要权衡。不要把一个任务的损失套到另一个任务上。

第八，预训练特征的位置：ViT/自监督特征擅长语义，但稠密任务需要高分辨率、局部细节和多尺度信息；换 backbone 或迁移到分割、深度、光流时，要关注步长、特征分辨率和解码器设计。

## 7. 与本课机制实验的对应

实验是 `impl/run.py`：在 $32\times32$ 合成彩色矩形图上训练 233,992 参数的小型 DETR。生成 1–3 个不重叠的矩形，颜色即类别；6 个 object queries；编码器/解码器各 2 层，$d=64$，4 个头；匹配与损失分别由 `batch_matching_cost`、`match_batch`、`batch_set_loss`、`detr_set_loss` 实现。训练 600 步，batch 24，AdamW 学习率 $10^{-3}$，辅助层权重 0.5。

在 128 张固定合成测试图上，CPU 运行（seed 1234）得到：匈牙利匹配下平均匹配 IoU 0.6995、匹配框 L1 误差 0.0890、匹配类别准确率 0.9725、IoU 0.5 下检测 precision 0.9382、recall 0.9529；若把匹配换成“第 $i$ 个 query 硬配第 $i$ 个 GT”，平均 IoU 只有 0.1342、匹配 L1 0.5894、类别准确率 0.2431。这个对照直观说明：集合预测的关键不是 query 数量，而是让预测与 GT 之间用代价驱动的匹配建立对应。默认自动选择 GPU 时结果在同一数量级（平均 IoU 0.6979），完整数字和复现命令见 `impl/results.md`。本实验只覆盖检测，不覆盖分割、深度、姿态和光流；后者的梯度与指标需在 `real_practice` 的真实任务里验证。

## 8. 自测与论文阅读提示

自测：（1）为什么检测损失不能直接按 GT 顺序逐框回归？（2）匹配代价和集合损失分别对哪些项求和？（3）未匹配 query 为什么要有 no-object 目标？（4）IoU 和 GIoU 的梯度在什么情况下会消失？（5）object queries 与 anchor 有什么本质区别？（6）为什么 DETR 去掉 NMS 却训练更慢？（7）语义分割、深度、光流的损失与检测有何不同？

阅读路线：先读 DETR 第 3 节（特别是 3.1 的匹配与损失、3.2 的架构）和 Figure 2，再读第 4 节训练细节与消融，最后读附录中编码器/解码器层数、辅助损失和位置编码的分析。然后对照官方仓库 `facebookresearch/detr` 的 `models/matcher.py`、`models/criterion.py`，再读 Deformable DETR 理解收敛慢与高分辨率代价的改进。若延伸到分割，读 Mask2Former 或 DETR 的 panoptic 扩展；深度可读 DPT/MiDaS；光流可读 FlowNet/PWC-Net；姿态可读 HRNet 或 keypoint heatmap 方法。读论文时拿本课 toy 与论文的差异对照：数据是合成小图而非 COCO、backbone 是三层 CNN 而非 ResNet-50、query 是 6 个而非 100 个、位置编码是可学习表而非 2D 正弦、训练步数只有 600 而非数百 epoch。
