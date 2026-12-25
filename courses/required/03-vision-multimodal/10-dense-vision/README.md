# 10 · 视觉稠密任务：目标检测、分割、深度/姿态/光流

> M1 · 视觉与跨模态基础　｜　必修　｜　主论文：**End-to-End Object Detection with Transformers**

> **提示**：本课把分割、深度、姿态、光流放在概念层讲解，机制实验只跑检测集合预测；它们需要各自的输出头、损失和真实数据，见 real_practice。

## 先修

08 · ViT、09 · 视觉自监督：对比学习与掩码建模

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [原始论文详解](paper/README.md)

## 为什么读它

图像分类只给整图一个标签；检测、语义/实例分割、深度、姿态和光流要输出与空间绑定的结果。DETR 把检测改写为集合预测，用匈牙利匹配和 object queries 去掉 anchor 与 NMS，是理解稠密视觉任务接口的关键一课。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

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

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：End-to-End Object Detection with Transformers
- 作者：Nicolas Carion 等
- 发表：ECCV 2020（2020）
- arXiv：<https://arxiv.org/abs/2005.12872>
- 本地英文原文：尚未下载（PDF 不提交到 Git）

### 1. 研究背景与问题

在 DETR 之前，主流目标检测器延续 R-CNN 系列的两阶段思路或 SSD、YOLO、RetinaNet 等一阶段思路。它们通常依赖 anchor 或候选区域来生成密集的框，再用分类头和回归头逐框预测，最后通过非极大值抑制（NMS）去掉重复框。这套流程有效，但包含大量手工设计的组件：anchor 的数量、尺寸和长宽比需要针对数据分布调参；候选区域和 NMS 的阈值与执行方式影响速度与精度；每个真值往往对应多个正样本 anchor，模型通过一对多分配来学习。于是检测器的行为不只由损失函数决定，还由这些启发式分配与后处理共同决定。

论文要回答的问题是：能否把目标检测直接写成一个集合预测问题，用一个端到端的网络从图像中一次性输出一组无序的框与类别，并让训练目标自己解决“哪个预测对应哪个物体”和“如何避免重复”的问题。真正困难的地方有三点。第一，监督是无序集合，损失必须对预测的排列不变；如果按固定顺序逐元素回归，模型会被迫学习一个没有意义的顺序。第二，集合长度可变，而网络输出的数量固定，需要引入 no-object 类来处理“剩余预测”。第三，一对多分配与 NMS 是过去精度的来源之一，改成直接集合预测后，需要证明模型仍能取得有竞争力的精度和速度。论文尝试用 Transformer 和二分匹配回答这些问题。

### 2. 核心贡献

第一，论文把检测表述为直接集合预测：模型固定输出一组预测，训练时用基于二分匹配的全局集合损失在预测与真值之间建立一一对应，从目标函数层面保证每个物体只被一个预测负责。这使推理阶段不再需要 NMS，也不需要 anchor 生成和候选框筛选等手工组件。

第二，论文提出一个基于 Transformer 编码器-解码器的检测架构。CNN backbone 提取图像特征，编码器建模全局上下文，解码器使用一组可学习的 object queries，通过自注意力与对图像特征的交叉注意力并行地产生所有预测。与自回归解码不同，所有 query 可以在一次前向中同时预测。

第三，论文在 COCO 检测上给出了与经过充分调优的 Faster R-CNN 基线相当的结果，并在论文的比较中显示运行时间也具有竞争力；整个流程更简单，端到端训练。摘要还指出，该方法可以统一地推广到全景分割（panoptic segmentation），并取得有竞争力的结果，从而展示出同一套集合预测框架同时处理 thing 与 stuff 的潜力。

第四，论文通过消融与误差分析讨论了编码器/解码器层数、位置编码、辅助解码损失、训练长度等设计的影响，并报告了其在物体尺度和重复预测方面的行为，为后续工作（如 Deformable DETR）指明了改进方向。

### 3. 方法与结构

DETR 的输入是图像，输出是固定大小为 $N$ 的预测集合，论文中 $N=100$。设一张图的真值为 $M$ 个对象，$y_i=(c_i,b_i)$；预测为 $\hat y_j=(\hat c_j,\hat b_j)$。训练时先求预测与真值之间的最优二分匹配：

$$
\hat{\sigma}=\arg\min_{\sigma\in\mathfrak{S}_M}\sum_{i=1}^{M}
\left[
-\mathbb{1}[c_i\neq\varnothing]\hat p_{\sigma(i)}(c_i)
+\mathbb{1}[c_i\neq\varnothing]\mathcal{L}_{box}(b_i,\hat b_{\sigma(i)})
\right].
$$

其中 $\hat p_j(c)$ 是预测 $j$ 对类别的 softmax 概率；匹配代价只使用真实类别的概率和框项，不使用 no-object 概率。框项由 L1 与 GIoU 组成：

$$
\mathcal{L}_{box}(b_i,\hat b_j)
=\lambda_{L1}\|b_i-\hat b_j\|_1
+\lambda_{giou}\left(1-\mathrm{GIoU}(b_i,\hat b_j)\right),
\qquad
\mathrm{GIoU}(A,B)=\mathrm{IoU}(A,B)-\frac{|C\setminus(A\cup B)|}{|C|}.
$$

匹配完成后再计算 Hungarian 损失：匹配上的预测做真实类别的交叉熵和框回归，未匹配的预测做 no-object 分类；no-object 类的权重由 $eos$ 系数控制（论文使用 0.1）。分类损失对全部 $N$ 个预测计算，框损失只对匹配上的预测计算。论文还在每个解码器层后附加辅助预测头与 Hungarian 损失，帮助浅层 query 也学会类别与框。

结构上，backbone 为 ResNet-50（也可替换为 ResNet-101），在 $1\times1$ 卷积把通道降到 $d$ 后展平为 token 序列，并加上位置编码。编码器由若干层自注意力与逐位置前馈网络组成，每层有残差和 LayerNorm；解码器同样堆叠，但每层包含 query 自注意力、query 对编码器输出的交叉注意力以及前馈网络。输入解码器的是 $N$ 个可学习的 object queries，它们通过自注意力彼此通信，通过交叉注意力读取图像特征。解码器隐状态经过两个预测头：线性层输出 $C+1$ 个类别（真实类加 no-object），三层 ReLU MLP 输出 4 个框参数，框使用归一化的 $(c_x,c_y,w,h)$ 并经过 sigmoid。论文配置中，编码器和解码器各 6 层，$d=256$，8 个注意力头，前馈维度为 2048，并大量使用 dropout 做正则化。

### 4. 数据、训练与实验设置

主要实验在 COCO 2017 检测集上进行，使用约 11.8 万张训练图和 5 千张验证图（数字为常见 COCO 统计）；评价采用标准 COCO 检测指标，包括不同 IoU 阈值下的平均精度 AP 以及按物体尺寸划分的 APs、APm、APl。训练和评估使用论文设定的输入缩放方式（评估常用短边约 800 像素、长边不超过约 1333 像素），从而得到与 backbone 步长对应的特征图；backbone 使用 ImageNet 预训练权重。论文使用 AdamW 优化器，主学习率约为 $10^{-4}$、backbone 约为 $10^{-5}$，weight decay 约为 $10^{-4}$，batch 约为 16 张图；训练约 300 个 epoch，并在训练中途降低一次学习率。训练时长和输入尺度会显著影响结果；论文报告其训练需要多块 GPU、持续数天量级的时间，远长于许多 anchor-based 检测器的常用训练日程。

对比对象是 Faster R-CNN 等经过精心调优的检测基线。为了与这些强基线公平比较，论文在训练时长、backbone 和图像尺度上做了控制，并报告了 DETR 在达到可比精度时所需的训练成本。训练之外，作者进行了多项消融：改变编码器和解码器层数、改变位置编码的注入方式、移除或加入辅助解码损失、改变训练 epoch 数，并分析不同物体尺度下的 AP。论文还扩展出一个 panoptic segmentation 版本：在解码器输出上增加 mask 预测分支，让每个 query 同时给出类别、框与像素 mask，从而在统一框架下处理 COCO panoptic 的 thing 与 stuff 类别。该扩展需要使用分割标注，训练目标会在检测损失之外增加 mask 损失；具体结构和训练细节见论文原始章节。论文重点报告了检测与全景分割两类任务，没有系统覆盖视频、三维或开放词汇检测等设置。

### 5. 主要结果与证据

论文的主要证据是：在 COCO 上，DETR 的检测精度与 Faster R-CNN 基线相当，同时不再需要 NMS 和 anchor 设计；在论文报告的比较中，其运行时间也具有竞争力。由于整个流程只由 CNN、Transformer、匹配损失和两个预测头构成，模型更容易替换 backbone、迁移到其他数据集，或扩展到分割任务。作者报告其全景分割扩展取得了有竞争力的结果，展示了 object queries 同时承担检测与 mask 预测的可行性。

训练行为方面，论文观察到一个重要现象：DETR 在较大物体上表现较好，但在小物体、拥挤或目标密集的场景中仍有明显不足；训练也更依赖长日程。这个现象与一对一匹配的稀疏监督有关：每个真值只产生一个负责预测，模型需要更多样本与 epoch 才能学会稳定地把不同 query 对应到不同物体。消融还显示，Transformer 解码器、对编码器输出的交叉注意力、object queries 以及合适的位置编码对最终结果都很重要；辅助解码损失有助于训练。论文也讨论了重复预测问题：由于每个真值只匹配一个 query，推理时模型通常不会产生大量重复框，因而无需 NMS 作为后处理；但这并不意味着任何情况下都不会出现重复。

与“直接对框做回归”的一阶段检测器相比，DETR 的优势不在于每个预测更准，而在于去掉了分配启发式和后处理，使训练目标、结构和推理路径更统一；代价是训练更慢，且在尺度分布上与小物体检测器相比仍有差距。

### 6. 局限与影响

局限之一，是训练收敛慢。为了达到与 Faster R-CNN 相当的精度，DETR 需要数百个 epoch 和多块 GPU 训练数天，这对资源有限的团队不友好。一对一匹配虽然消除了 NMS，却让每个物体只获得一个正样本，监督信号稀疏；box 回归早期不准确时，匹配也会不稳定，进一步拖慢学习。后续 Deformable DETR 通过多尺度可变形注意力等设计显著缩短了训练时间，也提升了小物体表现。

局限之二，是计算与分辨率的代价。编码器自注意力对 token 数的复杂度是平方级，输入分辨率提高时显存和计算都会快速增长；DETR 使用下采样 $1/32$ 的特征图，在检测小物体时丢失细节。这种冲突在后续工作中通过多尺度特征、稀疏注意力或层级结构缓解，但原始 DETR 没有解决。

局限之三，是实验范围。论文主要围绕 COCO 检测和全景分割展开，尚未研究视频、三维、开放词汇或交互式检测；全景分割扩展虽然统一，但仍需要为 mask 分支加入额外设计与分割标注。论文报告的“与 Faster R-CNN 相当”是在特定训练日程和比较协议下成立的，不能简单外推为所有数据规模和硬件条件下的优势。

影响方面，DETR 把目标检测的形式从“密集框 + NMS”转向“集合预测 + 二分匹配”，把 Transformer 的解码器与 object queries 引入视觉检测，直接启发了后续一整套 query-based 检测器与分割模型。Deformable DETR、Conditional DETR、DAB-DETR、DN-DETR、DINO 等工作继续改进匹配、query 表示、去噪训练与训练日程；Mask2Former 等模型把 object query 推进到统一的语义/实例/全景分割；DETR3D 一类工作则把集合预测用于三维检测。今天理解 dense prediction 中的 query、匹配、去噪和 mask 解码，DETR 仍是绕不开的起点。

### 7. 阅读路线与思考题

建议先读摘要和引言，抓住“集合预测 + 二分匹配 + Transformer 编码器-解码器”这三个关键词；再读第 3.1 节的匹配代价与 Hungarian 损失，逐项对照公式，注意匹配代价与最终损失中 no-object 的处理不同；然后读第 3.2 节的结构和 Fig. 2，把 backbone、位置编码、编码器、object queries、解码器注意力、分类头与框头的张量形状画出来。第 4 节训练细节与消融实验可以用来理解收敛慢、辅助损失和物体尺度问题。最后读官方代码 `facebookresearch/detr` 中的 `models/matcher.py` 与 `models/criterion.py`，把论文公式和实现里的矩阵索引对应起来。延伸阅读可从 Deformable DETR（arXiv:2010.04159）开始，再看 DAB-DETR（arXiv:2201.12329）、DN-DETR（arXiv:2203.01305）、DINO（arXiv:2203.03605）和 Mask2Former（arXiv:2112.01527）。

带着以下问题阅读：第一，为什么将检测写成无序集合后，损失必须对排列不变？如果直接按 GT 顺序回归，会发生什么？第二，匹配代价与 Hungarian 损失各自包含哪些项，为什么未匹配的 query 需要 no-object 目标？第三，object queries 与 anchor 的本质区别是什么？query 自注意力与对编码器特征的交叉注意力分别解决什么问题？第四，为什么 DETR 的训练比 Faster R-CNN 慢？这对后续工作意味着什么？第五，L1 与 GIoU 各有什么作用，为什么论文不只用其中一个？第六，全景分割扩展如何让检测的 query 同时预测 mask？第七，“不需要 NMS”是否意味着推理完全没有后处理？读完后尝试用本课 `impl/` 的 toy 代码验证匹配、损失和指标的计算，再思考如何把框架迁移到分割、深度、姿态或光流任务。

## 扩展论文

- [DETR 论文（arXiv:2005.12872）](https://arxiv.org/abs/2005.12872)
- [Deformable DETR 论文（arXiv:2010.04159）](https://arxiv.org/abs/2010.04159)
- [Mask2Former 论文（arXiv:2112.01527）](https://arxiv.org/abs/2112.01527)

## 官方资源

- [官方代码（facebookresearch/detr）](https://github.com/facebookresearch/detr)
- [技术文档（Hugging Face DETR）](https://huggingface.co/docs/transformers/model_doc/detr)

## 学习仓库与补充资料

- [lucidrains/detr-pytorch（从零实现）](https://github.com/lucidrains/detr-pytorch)
- [Deformable DETR（改进收敛与多尺度）](https://github.com/fundamentalvision/Deformable-DETR)

## 读完要能回答

1. 为什么检测的监督是一个无序集合？如果按 GT 顺序逐元素回归会发生什么？
2. 匈牙利匹配的匹配代价和集合损失各自包含哪些项？匹配时为什么不用 no-object 概率？
3. DETR 为什么可以去掉 NMS 和 anchor？这种一对一监督有什么训练代价？
4. object queries 是什么？解码器的自注意力与交叉注意力分别让 query 读取什么信息？
5. IoU 和 GIoU 有什么区别？为什么框回归同时使用 L1 和 GIoU？
6. 语义分割、深度估计、光流和姿态估计的输出形式与常用损失分别是什么？
7. DETR 在小物体、密集场景和训练收敛速度上有哪些已知不足？

## 机制实验（本地可跑）

在 32×32 合成彩色矩形图上训练极小的 DETR 风格检测器：三层 CNN + 2 层 Transformer 编解码器 + 6 个 object queries，手写匈牙利匹配和集合损失；在固定测试集上报告匹配 IoU、框 L1 误差、类别准确率和 IoU=0.5 的 precision/recall，并用“按索引配对”做对照。单次 CPU 运行约 17 秒。

## 真实任务（作品集）

用官方 DETR 或 Hugging Face DETR 在 COCO val2017 子集上做推理和微调，用 COCO API 报告 AP、AP50、AP75、APs/APm/APl，并分析小物体、密集场景和重复框的失败案例；再用 DETR 的 panoptic 扩展或 Mask2Former 做一次实例/全景分割实验，记录 PQ/mAP 和 query 设计的影响。有余力时把 query 接口迁移到深度、关键点或光流任务做小规模对照。

## 完成标准

- [ ] 能用自己的话解释集合预测与一对一匹配，并说明 DETR 为何不需要 NMS 和 anchor。
- [ ] 能手写或读懂匈牙利匹配的匹配代价、集合损失与 no-object 处理。
- [ ] 能说清 TinyDETR 的数据流、张量形状和 object queries 的作用。
- [ ] 能运行实验并解释匹配 IoU、匹配 L1 误差、precision/recall，以及匈牙利匹配与按索引匹配的差距。
- [ ] 能区分检测、语义/实例分割、深度、姿态与光流的输出形式、指标和常见损失。

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：09 · 视觉自监督：对比学习与掩码建模](../09-self-supervised-vision/README.md) · [下一站：11 · CLIP →](../11-clip/README.md)
