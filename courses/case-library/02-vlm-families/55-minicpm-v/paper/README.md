# MiniCPM-V · 原始论文详解

- 标题：MiniCPM-V: A GPT-4V Level MLLM on Your Phone
- 作者：Tianyu Yu, Yuan Yao 等（OpenBMB / 清华大学等）
- 发表：arXiv preprint / 技术报告（2024）
- arXiv：<https://arxiv.org/abs/2408.01800>
- 本地英文原文：`paper.pdf`（已下载；PDF 不提交到 Git）

## 1. 研究背景与问题

多模态大模型的能力快速提升，但主流模型参数巨大、依赖云端 GPU，难以在手机、笔记本等端侧设备上离线运行，限制了隐私、离线、低功耗等场景的应用。端侧设备的内存和算力有限，又要求模型能处理高分辨率图像（OCR、文档、表格）、支持多语言并保持可信。直接送入高分辨率图像会让视觉编码器产生上万的 patch token，超过移动设备的处理能力；而把视觉 token 压得太狠又会损失文字细节。MiniCPM-V 系列（2024 年 2 月的 1.0 2B、4 月的 2.0 2B、5 月的 MiniCPM-Llama3-V 2.5 8B）以“端侧可部署”为目标，本文以最新的 2.5 8B 为例，系统介绍其架构、预训练与对齐、端侧部署方法，核心问题是：如何在 8B 级参数下达到接近 GPT-4V 的综合表现，同时支持 180 万像素任意宽高比的高分辨率 OCR、较低幻觉、30 多种语言，并能在手机上高效运行？论文还提出“MLLM 的摩尔定律”这一观察：达到 GPT-4V 水平所需的模型尺寸在快速下降，而端侧算力在上升。

## 2. 核心贡献

第一，开源 MiniCPM-V 系列并提出一套端侧高效多模态模型方案：视觉编码器采用 SigLIP SoViT-400m/14，压缩层采用一层交叉注意力的 Perceiver Resampler 结构，语言模型用 Llama3-8B，总参数 8B。第二，提出自适应视觉编码（借鉴 LLaVA-UHD）：按图像宽高比和分辨率把图像切成 slices，每个 slice 缩放到 ViT 的预训练尺度，再与原始整图一起送入编码器；每个 slice 的 1024 个视觉 token 被压缩为 96 个 query token，从而在保留高分辨率细节的同时控制 LLM 输入长度，上限为 10 个 slice、180 万像素（如 $1344 \times 1344$）。第三，在 OpenCompass 的 11 个基准上，MiniCPM-Llama3-V 2.5 超过 GPT-4V-1106、Gemini Pro 和 Claude 3；在 OCRBench 上超过 GPT-4V、Gemini Pro 与 Qwen-VL-Max，并支持表格转 Markdown 与全文转录。第四，通过 RLAIF-V 与 RLHF-V 对齐提升可信度，Object HalBench 上的幻觉率低于 GPT-4V-1106；借助多语言 LLM 与高质量多语言指令数据支持 30 多种语言，并在预训练中探索数据打包、caption 重写、多语言泛化等配方。第五，系统集成量化、内存优化、编译优化与 NPU 加速等端侧部署手段，并给出端侧部署的实践与结果。

## 3. 方法与结构

模型由三部分组成：视觉编码器（SigLIP SoViT-400m/14）、压缩层（一层交叉注意力的 Perceiver Resampler，带二维位置编码）与 LLM（Llama3-8B）。数据流为：图像先按自适应视觉编码切成多个 slice 并加一张整图，逐 slice 送入视觉编码器；每个 slice 的 token 被压缩层压缩成固定数量的查询 token，再与文本 token 一起送入 LLM。自适应切分的规则是：设图像分辨率为 $(W_I,H_I)$，视觉编码器预训练的输入尺度为 $(W_v,H_v)$，理想 slice 数为

$$ N = \left\lceil \frac{W_I \cdot H_I}{W_v \cdot H_v} \right\rceil. $$

对每个候选的行列分解 $(m,n)$（满足 $m \cdot n = N$），用

$$ S(m,n) = -\left|\log\frac{W_I/m}{H_I/n} - \log\frac{W_v}{H_v}\right| $$

衡量切块宽高比与 ViT 预训练宽高比的接近程度，取分数最高者为划分；当 $N$ 为质数或可选分解少时，还在 $N-1$、$N$、$N+1$ 的候选分解中挑选。论文把 slice 数限制在 $N<10$，以 180 万像素左右作为实用上限。每个 slice 再按面积等比缩放到 $W_v \times H_v$ 附近，并对 ViT 的位置嵌入做二维插值：把原来的 1D 位置嵌入 $P_1 \in \mathbb{R}^{Q \times l}$ 重排为 $q \times q \times l$（$Q=q \times q$），再二维插值到该 slice 的 patch 网格；同时把原始整图也作为一个额外 slice，以补充全局信息。切片编码后每个 slice 产生 1024 个 token（$32 \times 32$）；压缩层用一组可学习的 query 和一层交叉注意力，并加入二维位置信息，把每个 slice 的 1024 个 token 压成固定数量：早期 V1/2 为 64 个，MiniCPM-Llama3-V 2.5 为 96 个。为让模型区分 slice 的相对位置与行结构，每片 token 被 `<slice>` 和 `</slice>` 包裹，行之间用换行 token 分隔；这样才能让 LLM 知道“这一段来自图像的哪个位置”。

## 4. 数据、训练与实验设置

预训练分三个阶段：Stage-1 冻结视觉编码器与 LLM，只训练随机初始化的压缩层，输入分辨率 224，数据是从 caption 数据中抽取的 2 亿条样本；Stage-2 把输入分辨率从 224 提升到 448，解冻并训练整个视觉编码器，数据为另外 2 亿条 caption；Stage-3 训练视觉编码器与压缩层以适配自适应视觉编码，数据除 caption 外加入 OCR 数据，LLM 保持冻结。论文给出的预训练数据表包括英文 caption 约 4.1 亿、中文 caption 约 1.1 亿、英文 OCR 约 3900 万、中文 OCR 约 1100 万，来源包括 COCO、VG、CC3M/CC12M、LAION-COCO、COYO、LAION-2B 以及中文 AIC、LAION-2B-Chinese、Wukong 等；OCR 数据包括 WIT、IDL、SynthText、SynthDoG 与 LAION-2B-OCR 等。为处理网络 caption 的质量问题，论文用一个由 GPT-4 标注少量种子样本、再微调得到的 LLM 做 caption 重写；为提升训练效率，采用 data packing，把多个不同长度的样本拼进固定长度序列，并修改 position ids 与 attention mask，论文报告这可在预训练阶段带来 2 到 3 倍加速。由于模型只在英文和中文多模态数据上预训练，多语言能力通过强多语言 LLM 的“支点”加上轻量多语言 SFT 推广，最终支持 30 多种语言。SFT 数据分成 Part-1 与 Part-2 拼接：Part-1 侧重基础识别与回答，覆盖短 caption、VQA、知识、grounding、推理、数学、OCR 与多轮对话；Part-2 从 Part-1 采样并加入更多 OCR、图表、文档、ArxivQA 等高级能力数据。可信度方面，采用 RLAIF-V（模型生成回答、收集 AI 反馈、用 DPO 优化）和 RLHF-V；评测使用 OpenCompass 的 11 个基准、OCRBench、Object HalBench 与多语言评测，基线包括 GPT-4V-1106、Gemini Pro、Claude 3、Qwen-VL-Max 等。

## 5. 主要结果与证据

主要结果的证据集中在四类。第一是综合能力：论文报告 MiniCPM-Llama3-V 2.5 在 OpenCompass 的 11 个基准上超过 GPT-4V-1106、Gemini Pro 和 Claude 3，这是 8B 级端侧模型达到 GPT-4V 水平的主要依据。第二是 OCR 与高分辨率：在 OCRBench 上，2.5 超过 GPT-4V、Gemini Pro 与 Qwen-VL-Max，并展示表格转 Markdown、整页 OCR 转录等能力；这来自 180 万像素（如 $1344 \times 1344$）的任意宽高比输入与每 slice 96 个压缩 query 的配合，而不是单纯增加参数。第三是可信度：论文在 Object HalBench 上报告低于 GPT-4V-1106 的幻觉率，RLAIF-V 的消融显示加入 AI 反馈的 DPO 后有帮助，RLHF-V 也被用于行为对齐。第四是效率与端侧部署：论文通过量化、内存优化、编译优化与 NPU 加速在手机上部署，并报告 data packing 在预训练阶段 2 到 3 倍的加速；多语言方面，通过多语言 LLM 与轻量 SFT 在 30 多种语言上展示泛化。论文还把系列演进（2B 到 8B）总结为“MLLM 的摩尔定律”：达到 GPT-4V 水平所需的模型规模在下降，端侧算力在上升。需要注意的是，这些对比大多按各自的评测协议给出，OpenCompass 举的是平均分，OCRBench 侧重 OCR 能力，端侧部署的结果依赖硬件、量化格式与运行时配置；论文的“GPT-4V 级”结论主要指向综合评测而非所有任务。

## 6. 局限与影响

局限方面：第一，8B 模型与手机端的内存、算力仍存在张力，量化会损失精度，端侧部署的配置和优化需要工程投入；论文的“GPT-4V 级”是基准层面的结论，不等于所有任务都与 GPT-4V 相当。第二，180 万像素、$N<10$ 的切分上限是人为限制，更高分辨率、极端长宽比、旋转文字、密集表格等场景可能被切坏或缩小失真。第三，每个 slice 压成 96 个 query 是较强的信息瓶颈，对极小文字、细线、空间定位和复杂表格可能损失细节；查询数量与质量之间的权衡仍需按任务调节。第四，OCR 与文档能力虽然突出，但 OCR 仍有识别错误、表格结构还原失败和幻觉；可信度对齐只覆盖了部分基准，RLAIF-V/RLHF-V 依赖 AI 反馈，可能继承反馈模型的偏差。第五，多语言能力以中英文预训练加多语言 SFT 实现，实际低资源语言能力与 30 多种语言的数量不能直接等同；论文覆盖的 VQA/OCR/文档任务较多，但对视频、多图、长上下文和复杂推理的系统支持有限。第六，端侧实验是特定机型、量化和运行时下的报告，不能一般化为所有设备。影响方面，MiniCPM-V 把“端侧可部署、高分辨率 OCR、低幻觉、多语言”作为工程目标，Perceiver Resampler 加自适应 slice 的方案被后续 MiniCPM-V 2.6、4.0、4.5 延续，并逐步加入多图/视频、3D-Resampler 与混合推理；RLAIF-V/RLHF-V 的偏好对齐实践也被后续模型采用。它证明了在 8B 级模型上通过数据、架构与对齐的配合可以实现相当强的多模态能力，推动了端侧多模态模型的研究与开源。

## 7. 阅读路线与思考题

建议先读摘要与引言，理解“端侧、GPT-4V 级、高分辨率 OCR、可信、多语言”的目标；再读第 3 节的自适应视觉编码与压缩层，配合公式理解 slice 划分、位置插值与 token 压缩；然后读第 4 节的预训练三阶段、数据组成、caption 重写、data packing 与 RLAIF-V；最后看第 5、6 节的评测与端侧部署。思考题：(1) 为什么高分辨率图像不能整张送入 ViT？切片加缩略图带来了哪些优点和新的成本？(2) 计算理想 slice 数 $N$ 后，为什么还要在 $N-1$、$N$、$N+1$ 的分解中挑选？公式 $S(m,n)$ 衡量的是什么？(3) 为什么要在每个 slice 上做二维位置嵌入插值？不插值会怎样？(4) 96 个 query 足以覆盖 1024 个视觉 token 的信息吗？对于小字 OCR、定位和表格，query 数量应如何权衡？(5) 三阶段预训练为什么分别冻结不同模块？如果一开始就联合训练，会遇到什么问题？(6) data packing 如何提升吞吐，又会带来位置 ids 与 attention mask 的什么风险？(7) RLAIF-V 的 DPO 信号从哪里来？它可能怎样影响幻觉与事实性？(8) “MLLM 的摩尔定律”是严格的趋势预测吗？本论文与后续版本的结果能支持到什么程度？
