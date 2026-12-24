# 55 · MiniCPM-V

> C · 模型家族与专题案例库　｜　案例库　｜　主论文：**MiniCPM-V: A GPT-4V Level MLLM on Your Phone**

## 先修

无

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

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

MiniCPM-V 关注端侧和高效多模态理解，适合研究小参数模型如何做高分辨率图像、视频和 OCR。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

MiniCPM-V 的目标之一是端侧高效多模态理解：在手机等有限内存/算力设备上处理高分辨率图像、OCR、多图与视频。高分辨率图像经视觉编码器会产生大量 patch token，而语言模型的上下文与显存有限；MiniCPM-V 早期版本使用 SigLIP 视觉编码器加 Perceiver Resampler，把大量视觉 token 压缩成固定数量（如 64）的 query token。要回答：小参数模型如何做高分辨率；自适应视觉编码与 token 压缩的取舍；端侧部署看哪些指标；OCR/多图/视频各自依赖什么设计；8B 级与 72B 模型的能力边界在哪里。

机制实验用一个小 CNN 和一层 cross-attention 重现 resampler 接口，并比较 query 数 4、16、64 的效果：数据仍是 $32\times32$ CIFAR，不能直接验证高分辨率 OCR，只验证“用 query 压缩视觉 token”的机制。

## 2. 前置知识

patch embedding、ViT 的 token 序列；注意力/交叉注意力；query、key、value 的形状；Perceiver Resampler/Q-Former 的角色；2D 位置编码；分辨率与 token 数关系；量化、显存、延迟、吞吐等部署指标；CIFAR 分类与过拟合。定义：图像 token $X\in\mathbb{R}^{N\times D}$，query $Q\in\mathbb{R}^{Q\times D}$，交叉注意力输出 $O=\mathrm{softmax}(QK^\top/\sqrt{d_k})V$，其中 $K,V$ 来自图像 token。$Q$ 通常远小于 $N$。

## 3. 核心概念与公式

PatchEmbed 用 $4\times4$、stride 4 卷积，把 $32\times32$ 图像变成 $8\times8=64$ 个 $D$ 维 token $X$。Resampler 有 $Q$ 个可学习 query（本课 $Q=\text{grid\_size}^2$：$2\to4$、$4\to16$、$8\to64$），以及 query 位置和图像位置。

本课 $\text{sincos\_2d}(H,W,D)$：行、列坐标分别归一化到 $[0,1]$；$D$ 分成两半，每半再分 sin/cos。与 V2PE 类似：行坐标 $y_i=i/(H-1)$，列坐标 $x_j=j/(W-1)$，频率 $\omega_k=10000^{-2k/(D/2)}$；每一轴的一半维度中，偶数维 sin、奇数维 cos；$x$ 与 $y$ 拼接得 $(N,D)$。对 query 的网格用 $\text{grid\_size}\times\text{grid\_size}$，对图像用 $8\times8$。

Resampler 前向（以代码为准）：$q=\mathrm{LN}(\text{query}+\text{query\_pos})$，重复到 batch，形状 $(B,Q,D)$；$kv=\mathrm{LN}(\text{image\_tokens}+\text{image\_pos})$，形状 $(B,N,D)$；$out=\mathrm{MultiheadAttention}(q,kv,kv)$，形状 $(B,Q,D)$；$out=\mathrm{LN}(out)$；最后乘可学习投影矩阵 proj，得 $(B,Q,D)$。输出 token 数与图像 token 数 $N$ 无关，只由 $Q$ 决定；这就是压缩的关键。代价是：query 数量太少会丢细节，太多则失去压缩意义。

压缩比可以写成 $R=N/Q$：本课 $N=64$，$Q=4/16/64$ 时分别是 16、4、1。真实模型把 $Q$ 个 token 交给 LLM，视觉 token 数量固定，从而限制上下文、显存和 prefill 计算；但视觉编码器和 resampler 仍需处理原分辨率，且 $Q$ 固定意味着分辨率越高，每个 query 承载的信息越多、越容易丢细节。

## 4. 模型结构 / 算法流程与数据流

MiniCPMV：PatchEmbed $\to$ PerceiverResampler(grid_size) $\to$ 对 $Q$ 个 query 求平均 $\to$ LayerNorm $\to$ Linear$(D,10)$。输入 $(B,3,32,32)$；PatchEmbed 输出 $(B,64,64)$；image_pos 形状 $(64,64)$，query_pos 形状 $(Q,64)$。`run.py` 分别训练 grid_size=2、4、8 三个模型，每个 8 epochs，batch=64，AdamW lr=2e-3，weight_decay=1e-4，随机种子固定，数据 2048 训练 / 512 测试。

注意：本课在 resampler 后对所有 query 取平均，用分类头输出；真实 MiniCPM-V 则把 Q 个视觉 token 接入 LLM 的序列，让语言模型逐 token 生成回答。平均池化是 toy 分类接口；若把本课做法直接套到 VLM，会丢失 query 之间的差异和位置，也不保留给 LLM 的 token 结构。

## 5. 训练目标与推理流程

本课用交叉熵，结果（本地 results.md）：query=4（grid 2）参数 25,290，test_acc=0.4023；query=16（grid 4）参数 26,058，test_acc=0.3477；query=64（grid 8）参数 29,130，test_acc=0.3379。更多 query 并未带来更高准确率，反而略低。合理的解释是：CIFAR 数据小（2048 张），query 少形成了更强的信息瓶颈/正则化，且 query 位置与输出头容量也随之变化；不能由此推出“真实高分辨率 OCR 也应该少 query”。

真实 MiniCPM-V 用更大的视觉编码器（课程材料提到 SigLIP）、更多数据与更高分辨率，需要足够 query 保留 OCR 与细节；它还会结合自适应视觉编码（按图像/任务分配视觉 token）、量化（如 int4/GGUF）等来适配端侧。推理流程通常包括：图像预处理与分辨率/分块选择 $\to$ 视觉编码 $\to$ resampler 压缩 $\to$ 拼接文本 token $\to$ LLM 生成；端侧部署需同时记录显存峰值、首 token 延迟、吞吐、功耗以及量化前后质量。

## 6. 关键设计取舍与常见误区

第一，“query 越多越好”不成立，也不等同“越少越好”。$Q$ 控制信息瓶颈和下游上下文成本；在小数据上少 query 可能因正则化更好看，但在高分辨率 OCR/细粒度任务上过少会丢失文字细节。正确做法是在目标任务上按质量—显存—延迟曲线选 $Q$。

第二，Resampler 不是简单的 token 丢弃或池化。它通过可学习的 query 和交叉注意力选择/汇总视觉信息，经过训练后不同 query 可关注不同区域或语义；本课只用一层 cross-attention，官方可能有多层/residual 等结构差异，不能把本课结构当成官方完整实现。

第三，位置信息不可忽略。Resampler 本身没有卷积，若 query 和图像 token 都不加位置，行列结构会丢失；本课同时给 query 和 image token 加 2D sincos，官方 resampler 也使用 2D 位置编码。位置编码让 attention 能区分“左上”和“右下”的 patch。

第四，小模型的能力边界要诚实。端侧模型在 OCR、文档、轻量多图任务上可以通过高分辨率与好数据做得不错，但开放世界知识、复杂推理、长上下文通常弱于更大模型；比较 8B 级与 72B 级要看同一任务、同一评测协议与推理预算，不能只凭参数量或个别样例下结论。本课没有实现自适应视觉编码、视频 3D-Resampler 和量化部署。

第五，部署指标要统一。显存、延迟、吞吐受 batch、分辨率、输出长度、量化方式、硬件与预热影响；比较时必须固定这些变量，并区分 prefill 与 decode。不要用单次计时或不同配置的数字下结论。

## 7. 与本课机制实验的对应

函数/模块：sincos_2d 生成 query 和图像的 2D 位置；PatchEmbed 输出 64 个视觉 token；PerceiverResampler 的 query/ln_q/ln_kv/attn/ln_post/proj 实现压缩；MiniCPMV 串联并分类。`run.py` 的 train_one 对每个 grid_size 训练 8 epochs，evaluate 输出 loss/acc，main 汇总三种 $Q$。

结果（本地 results.md）：$Q=4/16/64$ 的参数量为 25,290/26,058/29,130，test_acc=0.4023/0.3477/0.3379。注意第一次训练包含 CUDA 初始化，15.70s 与后续约 0.8s 不能直接比较速度。可做消融：改变 query 位置/图像位置是否加、改变 $Q$ 与分辨率、冻结视觉编码器、比较平均池化 vs 保留 query 接分类/LLM。

## 8. 自测与论文阅读提示

自测：1）Perceiver Resampler 用 query 从图像取了什么？2）query 数越多准确率一定越高吗？为什么？3）2D sincos 对 resampler 有什么帮助？4）高分辨率下视觉 token 数与显存如何权衡？5）MiniCPM-V 为什么适合手机端？6）本课 resampler 与 Q-Former、Qwen-VL adapter 有何相似之处？

阅读论文时先看整体架构（视觉编码器、resampler、LLM）与 token 预算，再看高分辨率/自适应编码、OCR 与多图/视频支持所需的数据和训练阶段；最后看端侧部署与量化实验。注意论文中的评测和本课 CIFAR 实验不可比。论文页面：https://arxiv.org/abs/2408.01800

## 原始论文详解

> 本节内容来自 `paper/README.md`；先读论文详解，再对照论文原文。

- 标题：MiniCPM-V: A GPT-4V Level MLLM on Your Phone
- 作者：Tianyu Yu, Yuan Yao 等（OpenBMB / 清华大学等）
- 发表：arXiv preprint / 技术报告（2024）
- arXiv：<https://arxiv.org/abs/2408.01800>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

### 1. 研究背景与问题

多模态大模型的能力快速提升，但主流模型参数巨大、依赖云端 GPU，难以在手机、笔记本等端侧设备上离线运行，限制了隐私、离线、低功耗等场景的应用。端侧设备的内存和算力有限，又要求模型能处理高分辨率图像（OCR、文档、表格）、支持多语言并保持可信。直接送入高分辨率图像会让视觉编码器产生上万的 patch token，超过移动设备的处理能力；而把视觉 token 压得太狠又会损失文字细节。MiniCPM-V 系列（2024 年 2 月的 1.0 2B、4 月的 2.0 2B、5 月的 MiniCPM-Llama3-V 2.5 8B）以“端侧可部署”为目标，本文以最新的 2.5 8B 为例，系统介绍其架构、预训练与对齐、端侧部署方法，核心问题是：如何在 8B 级参数下达到接近 GPT-4V 的综合表现，同时支持 180 万像素任意宽高比的高分辨率 OCR、较低幻觉、30 多种语言，并能在手机上高效运行？论文还提出“MLLM 的摩尔定律”这一观察：达到 GPT-4V 水平所需的模型尺寸在快速下降，而端侧算力在上升。

### 2. 核心贡献

第一，开源 MiniCPM-V 系列并提出一套端侧高效多模态模型方案：视觉编码器采用 SigLIP SoViT-400m/14，压缩层采用一层交叉注意力的 Perceiver Resampler 结构，语言模型用 Llama3-8B，总参数 8B。第二，提出自适应视觉编码（借鉴 LLaVA-UHD）：按图像宽高比和分辨率把图像切成 slices，每个 slice 缩放到 ViT 的预训练尺度，再与原始整图一起送入编码器；每个 slice 的 1024 个视觉 token 被压缩为 96 个 query token，从而在保留高分辨率细节的同时控制 LLM 输入长度，上限为 10 个 slice、180 万像素（如 $1344 \times 1344$）。第三，在 OpenCompass 的 11 个基准上，MiniCPM-Llama3-V 2.5 超过 GPT-4V-1106、Gemini Pro 和 Claude 3；在 OCRBench 上超过 GPT-4V、Gemini Pro 与 Qwen-VL-Max，并支持表格转 Markdown 与全文转录。第四，通过 RLAIF-V 与 RLHF-V 对齐提升可信度，Object HalBench 上的幻觉率低于 GPT-4V-1106；借助多语言 LLM 与高质量多语言指令数据支持 30 多种语言，并在预训练中探索数据打包、caption 重写、多语言泛化等配方。第五，系统集成量化、内存优化、编译优化与 NPU 加速等端侧部署手段，并给出端侧部署的实践与结果。

### 3. 方法与结构

模型由三部分组成：视觉编码器（SigLIP SoViT-400m/14）、压缩层（一层交叉注意力的 Perceiver Resampler，带二维位置编码）与 LLM（Llama3-8B）。数据流为：图像先按自适应视觉编码切成多个 slice 并加一张整图，逐 slice 送入视觉编码器；每个 slice 的 token 被压缩层压缩成固定数量的查询 token，再与文本 token 一起送入 LLM。自适应切分的规则是：设图像分辨率为 $(W_I,H_I)$，视觉编码器预训练的输入尺度为 $(W_v,H_v)$，理想 slice 数为

$$ N = \left\lceil \frac{W_I \cdot H_I}{W_v \cdot H_v} \right\rceil. $$

对每个候选的行列分解 $(m,n)$（满足 $m \cdot n = N$），用

$$ S(m,n) = -\left|\log\frac{W_I/m}{H_I/n} - \log\frac{W_v}{H_v}\right| $$

衡量切块宽高比与 ViT 预训练宽高比的接近程度，取分数最高者为划分；当 $N$ 为质数或可选分解少时，还在 $N-1$、$N$、$N+1$ 的候选分解中挑选。论文把 slice 数限制在 $N<10$，以 180 万像素左右作为实用上限。每个 slice 再按面积等比缩放到 $W_v \times H_v$ 附近，并对 ViT 的位置嵌入做二维插值：把原来的 1D 位置嵌入 $P_1 \in \mathbb{R}^{Q \times l}$ 重排为 $q \times q \times l$（$Q=q \times q$），再二维插值到该 slice 的 patch 网格；同时把原始整图也作为一个额外 slice，以补充全局信息。切片编码后每个 slice 产生 1024 个 token（$32 \times 32$）；压缩层用一组可学习的 query 和一层交叉注意力，并加入二维位置信息，把每个 slice 的 1024 个 token 压成固定数量：早期 V1/2 为 64 个，MiniCPM-Llama3-V 2.5 为 96 个。为让模型区分 slice 的相对位置与行结构，每片 token 被 `<slice>` 和 `</slice>` 包裹，行之间用换行 token 分隔；这样才能让 LLM 知道“这一段来自图像的哪个位置”。

### 4. 数据、训练与实验设置

预训练分三个阶段：Stage-1 冻结视觉编码器与 LLM，只训练随机初始化的压缩层，输入分辨率 224，数据是从 caption 数据中抽取的 2 亿条样本；Stage-2 把输入分辨率从 224 提升到 448，解冻并训练整个视觉编码器，数据为另外 2 亿条 caption；Stage-3 训练视觉编码器与压缩层以适配自适应视觉编码，数据除 caption 外加入 OCR 数据，LLM 保持冻结。论文给出的预训练数据表包括英文 caption 约 4.1 亿、中文 caption 约 1.1 亿、英文 OCR 约 3900 万、中文 OCR 约 1100 万，来源包括 COCO、VG、CC3M/CC12M、LAION-COCO、COYO、LAION-2B 以及中文 AIC、LAION-2B-Chinese、Wukong 等；OCR 数据包括 WIT、IDL、SynthText、SynthDoG 与 LAION-2B-OCR 等。为处理网络 caption 的质量问题，论文用一个由 GPT-4 标注少量种子样本、再微调得到的 LLM 做 caption 重写；为提升训练效率，采用 data packing，把多个不同长度的样本拼进固定长度序列，并修改 position ids 与 attention mask，论文报告这可在预训练阶段带来 2 到 3 倍加速。由于模型只在英文和中文多模态数据上预训练，多语言能力通过强多语言 LLM 的“支点”加上轻量多语言 SFT 推广，最终支持 30 多种语言。SFT 数据分成 Part-1 与 Part-2 拼接：Part-1 侧重基础识别与回答，覆盖短 caption、VQA、知识、grounding、推理、数学、OCR 与多轮对话；Part-2 从 Part-1 采样并加入更多 OCR、图表、文档、ArxivQA 等高级能力数据。可信度方面，采用 RLAIF-V（模型生成回答、收集 AI 反馈、用 DPO 优化）和 RLHF-V；评测使用 OpenCompass 的 11 个基准、OCRBench、Object HalBench 与多语言评测，基线包括 GPT-4V-1106、Gemini Pro、Claude 3、Qwen-VL-Max 等。

### 5. 主要结果与证据

主要结果的证据集中在四类。第一是综合能力：论文报告 MiniCPM-Llama3-V 2.5 在 OpenCompass 的 11 个基准上超过 GPT-4V-1106、Gemini Pro 和 Claude 3，这是 8B 级端侧模型达到 GPT-4V 水平的主要依据。第二是 OCR 与高分辨率：在 OCRBench 上，2.5 超过 GPT-4V、Gemini Pro 与 Qwen-VL-Max，并展示表格转 Markdown、整页 OCR 转录等能力；这来自 180 万像素（如 $1344 \times 1344$）的任意宽高比输入与每 slice 96 个压缩 query 的配合，而不是单纯增加参数。第三是可信度：论文在 Object HalBench 上报告低于 GPT-4V-1106 的幻觉率，RLAIF-V 的消融显示加入 AI 反馈的 DPO 后有帮助，RLHF-V 也被用于行为对齐。第四是效率与端侧部署：论文通过量化、内存优化、编译优化与 NPU 加速在手机上部署，并报告 data packing 在预训练阶段 2 到 3 倍的加速；多语言方面，通过多语言 LLM 与轻量 SFT 在 30 多种语言上展示泛化。论文还把系列演进（2B 到 8B）总结为“MLLM 的摩尔定律”：达到 GPT-4V 水平所需的模型规模在下降，端侧算力在上升。需要注意的是，这些对比大多按各自的评测协议给出，OpenCompass 举的是平均分，OCRBench 侧重 OCR 能力，端侧部署的结果依赖硬件、量化格式与运行时配置；论文的“GPT-4V 级”结论主要指向综合评测而非所有任务。

### 6. 局限与影响

局限方面：第一，8B 模型与手机端的内存、算力仍存在张力，量化会损失精度，端侧部署的配置和优化需要工程投入；论文的“GPT-4V 级”是基准层面的结论，不等于所有任务都与 GPT-4V 相当。第二，180 万像素、$N<10$ 的切分上限是人为限制，更高分辨率、极端长宽比、旋转文字、密集表格等场景可能被切坏或缩小失真。第三，每个 slice 压成 96 个 query 是较强的信息瓶颈，对极小文字、细线、空间定位和复杂表格可能损失细节；查询数量与质量之间的权衡仍需按任务调节。第四，OCR 与文档能力虽然突出，但 OCR 仍有识别错误、表格结构还原失败和幻觉；可信度对齐只覆盖了部分基准，RLAIF-V/RLHF-V 依赖 AI 反馈，可能继承反馈模型的偏差。第五，多语言能力以中英文预训练加多语言 SFT 实现，实际低资源语言能力与 30 多种语言的数量不能直接等同；论文覆盖的 VQA/OCR/文档任务较多，但对视频、多图、长上下文和复杂推理的系统支持有限。第六，端侧实验是特定机型、量化和运行时下的报告，不能一般化为所有设备。影响方面，MiniCPM-V 把“端侧可部署、高分辨率 OCR、低幻觉、多语言”作为工程目标，Perceiver Resampler 加自适应 slice 的方案被后续 MiniCPM-V 2.6、4.0、4.5 延续，并逐步加入多图/视频、3D-Resampler 与混合推理；RLAIF-V/RLHF-V 的偏好对齐实践也被后续模型采用。它证明了在 8B 级模型上通过数据、架构与对齐的配合可以实现相当强的多模态能力，推动了端侧多模态模型的研究与开源。

### 7. 阅读路线与思考题

建议先读摘要与引言，理解“端侧、GPT-4V 级、高分辨率 OCR、可信、多语言”的目标；再读第 3 节的自适应视觉编码与压缩层，配合公式理解 slice 划分、位置插值与 token 压缩；然后读第 4 节的预训练三阶段、数据组成、caption 重写、data packing 与 RLAIF-V；最后看第 5、6 节的评测与端侧部署。思考题：(1) 为什么高分辨率图像不能整张送入 ViT？切片加缩略图带来了哪些优点和新的成本？(2) 计算理想 slice 数 $N$ 后，为什么还要在 $N-1$、$N$、$N+1$ 的分解中挑选？公式 $S(m,n)$ 衡量的是什么？(3) 为什么要在每个 slice 上做二维位置嵌入插值？不插值会怎样？(4) 96 个 query 足以覆盖 1024 个视觉 token 的信息吗？对于小字 OCR、定位和表格，query 数量应如何权衡？(5) 三阶段预训练为什么分别冻结不同模块？如果一开始就联合训练，会遇到什么问题？(6) data packing 如何提升吞吐，又会带来位置 ids 与 attention mask 的什么风险？(7) RLAIF-V 的 DPO 信号从哪里来？它可能怎样影响幻觉与事实性？(8) “MLLM 的摩尔定律”是严格的趋势预测吗？本论文与后续版本的结果能支持到什么程度？

## 官方资源

- [官方代码（OpenBMB/MiniCPM-V）](https://github.com/OpenBMB/MiniCPM-V)
- [官方权重（MiniCPM-V 2.6）](https://huggingface.co/openbmb/MiniCPM-V-2_6)

## 学习仓库与补充资料

- [MiniCPM-V 官方 README 与模型列表](https://github.com/OpenBMB/MiniCPM-V)
- [MiniCPM-V 的量化/端侧部署说明](https://github.com/OpenBMB/MiniCPM-V)

## 读完要能回答

1. MiniCPM-V 如何在较小参数下处理高分辨率图像？
2. 自适应视觉编码和 token 压缩的取舍是什么？
3. 端侧部署需要关注哪些指标：显存、延迟、功耗？
4. MiniCPM-V 的 OCR/多图/视频能力分别依赖什么设计？
5. 8B 级 VLM 在 5090 上与 72B 模型的能力边界在哪？

## 机制实验（本地可跑）

在 5090 上运行 MiniCPM-V-2_6 的 int4 版本，测试多图、视频和 OCR；记录显存与延迟，并与 Qwen2.5-VL-7B 做 20 条样本对比。

## 完成标准

- [ ] 能对照本课 paper/README.md 的原始论文详解，讲清原始论文的问题、核心方法、关键实验和局限，并写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [← 上一站：54 · GLM-4.1V / GLM-4.5V](../54-glm-4.1v-4.5v/README.md) · [下一站：56 · MiniCPM-V 4.5 →](../56-minicpm-v-4.5/README.md)
