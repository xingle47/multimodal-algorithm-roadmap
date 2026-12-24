# 学习路线与阶段出口

这份路线把 64 门课按学习顺序编号为 **01–64**，再分成 **必修主线、方向选修、案例库** 三类：

- **必修 01–22**：`01` 基础诊断 → `02–06` LLM 基础 → `07–14` 视觉与跨模态基础 → `15–19` VLM 架构与训练 → `20–22` 数据、评测与对齐
- **选修 23–41**：生成、音频、视频、检索与文档、3D/具身/Agent、多模态推理
- **案例库 42–64**：模型家族与专题，按需阅读，不设进度

不要按编号从头刷到尾；先过 `01`，再走 `02–22` 主线，最后选 1–2 个方向。每门课先读 `lecture.md` 的知识点与原理讲解，再做 `impl/` 机制实验。

## 时间与终点

按每周 8-12 小时估算（含写代码、跑实验和评测，不只是读论文）：

| 阶段 | 课程编号 | 内容 | 建议时间 | 出口标准 |
|---|---|---|---|---|
| P0 | 01 | 基础诊断 + 补课 | 1-2 周（强基础可跳过） | 诊断 ≥80%；能不查资料写出训练循环、softmax+CE 梯度、bootstrap CI 和显存估算 |
| L | 02–06 | Transformer + LLM 组件、位置编码、优化器、推理效率 | 4-6 周 | 能解释 attention 形状、RMSNorm/SwiGLU、RoPE/ALiBi、AdamW/Adafactor、KV cache/GQA；能跑通一个小 LM 对照实验 |
| M1 | 07–14 | ViT、自监督、CLIP、SigLIP、融合、BLIP/BLIP-2、Flamingo | 5-7 周 | 能实现对比损失、Q-Former/Resampler/projector；能在真实图文数据上做检索/零样本实验并分析失败 |
| M2 | 15–19 | LLaVA/1.5、设计空间、OneVision | 4-5 周 | 能独立做一次 3B-7B VLM 的 LoRA/QLoRA 微调、评测和成本报告 |
| M3 | 20–22 | 数据、评测、对齐 | 3-5 周 | 能设计小评测集、做分层指标和 CI；能解释 DPO/RLHF/GRPO 并跑一个 toy 或真实偏好实验 |
| 项目 | — | 项目 A/B（见 [projects.md](projects.md)） | 4-6 周 | 2 个有基线、消融、误差分析和成本数据的作品集项目 |

主线和项目合计约 5-7 个月（每天 1.5-2 小时）；如果你已有数学、PyTorch 和训练经验，可以压缩第 01–06 课。
如果每天只有 1 小时，将估计时间乘以 1.5-2。**宁可把 M1/M2 做扎实，也不要为了“学完”刷完选修。**

## 0. P0（第 01 课）：先决定你到底会不会

1. 直接读 [第 01 课 · 基础诊断（数学·PyTorch·评测）](../courses/required/01-basic-diagnostics/01-p0-diagnostic/README.md)。
2. 先自己做 [foundations.md](foundations.md) 的检查清单，再运行 [impl/diagnostic.py](../courses/required/01-basic-diagnostics/01-p0-diagnostic/impl/diagnostic.py) 看分数。
3. 低于 80% 的模块按 [foundations.md](foundations.md) 的补课顺序补齐，2 周后再测。
4. 诊断通过就跳到第 02 课；不要重复上完整数学课。

P0 不是“学过某门课”的标签，而是你是否能独立完成下面这些动作：

- 画出训练循环和反向传播，解释 `zero_grad/backward/step` 的顺序；
- 手推 softmax + 交叉熵梯度；
- 解释矩阵乘法、广播、reshape 和 `transpose(-2,-1)` 在 attention 中的位置；
- 读懂一个 checkpoint 和验证集指标；
- 估算参数量、权重显存、激活显存和 KV cache。

## 1. L（第 02–06 课）：语言侧基础（必修）

顺序：

1. [第 02 课 · Transformer](../courses/required/02-llm-basics/02-transformer/README.md)：先掌握 attention、mask、位置编码和训练循环。
2. [第 03 课 · LLM 组件](../courses/required/02-llm-basics/03-llm-foundations/README.md)：BPE/tokenizer、RMSNorm、SwiGLU、因果注意力、采样。
3. [第 04 课 · 位置编码](../courses/required/02-llm-basics/04-llm-position-encoding/README.md)：sinusoidal、learned、relative、RoPE、ALiBi、NoPE、上下文扩展。
4. [第 05 课 · 优化器与训练工程](../courses/required/02-llm-basics/05-llm-training-optimizers/README.md)：SGD-M、Adam/AdamW、Adafactor、Lion、学习率、AMP、梯度检查点、ZeRO。
5. [第 06 课 · 推理效率](../courses/required/02-llm-basics/06-llm-inference-efficiency/README.md)：KV cache、MQA/GQA、FlashAttention、PagedAttention、量化、推测解码、MoE。

**必须做的最小实验**：用一个 tiny LM 比较至少两种位置编码或两种优化器；保存 loss、参数量、显存/耗时。
**不要做**：只读 LLaMA 论文但没有从零实现 RMSNorm/SwiGLU/RoPE，或者只跑 generation 不了解 KV cache。

## 2. M1（第 07–14 课）：视觉与跨模态基础（必修）

顺序：

1. [第 07 课 · ViT](../courses/required/03-vision-multimodal/07-vit/README.md)
2. [第 08 课 · 视觉自监督](../courses/required/03-vision-multimodal/08-self-supervised-vision/README.md)
3. [第 09 课 · CLIP](../courses/required/03-vision-multimodal/09-clip/README.md) → [第 10 课 · SigLIP](../courses/required/03-vision-multimodal/10-siglip/README.md)
4. [第 11 课 · 多模态融合](../courses/required/03-vision-multimodal/11-multimodal-fusion/README.md)
5. [第 12 课 · BLIP](../courses/required/03-vision-multimodal/12-blip/README.md) → [第 13 课 · BLIP-2](../courses/required/03-vision-multimodal/13-blip-2/README.md) → [第 14 课 · Flamingo](../courses/required/03-vision-multimodal/14-flamingo/README.md)

**必须做的最小实验**：

- 自己写 NT-Xent 和 sigmoid pairwise loss，比较 CLIP vs SigLIP 的 batch 敏感性；
- 在真实小图文数据上做 zero-shot/检索，按分辨率、prompt、类别分桶；
- 实现一个 latent bottleneck 或 Q-Former/Resampler，并记录视觉 token 数、参数量和显存；
- 对照 LLaVA 的 token 拼接 vs Flamingo 的 cross-attention/Q-Former。

**避免的坑**：把 CIFAR 分类准确率当作 VLM 能力；用同一张类名 prompt 当作"真实图文训练"；
只跑模型不统计视觉 token/延迟。

## 3. M2（第 15–19 课）：VLM 架构与训练（必修）

顺序：

1. [第 15 课 · LLaVA](../courses/required/04-vlm-training/15-llava/README.md) → [第 16 课 · LLaVA-1.5](../courses/required/04-vlm-training/16-llava-1.5/README.md)
2. [第 17 课 · Prismatic VLMs](../courses/required/04-vlm-training/17-prismatic-vlms/README.md)
3. [第 18 课 · What Matters When Building VLMs](../courses/required/04-vlm-training/18-what-matters-vlm/README.md)
4. [第 19 课 · LLaVA-OneVision](../courses/required/04-vlm-training/19-llava-onevision/README.md)

**阶段作品集（第一个项目）**：选一个窄场景，准备 200-500 条测试集；用 3B/7B VLM 做
zero-shot 基线，再 LoRA/QLoRA 微调；只改变一个变量（projector、分辨率、数据配比、冻结/解冻），
报告任务指标、p95 延迟、显存峰值和 10 个失败案例。

**出关检查**：

- 能解释 visual tokens 在 LLM 序列中的位置和 attention mask；
- 能解释两阶段训练分别冻结/训练什么；
- 能解释分辨率、token 数和显存的关系；
- 能说明你的测试集和训练集怎么隔离、怎么防止泄漏。

## 4. M3（第 20–22 课）：数据、评测与对齐（必修）

顺序：

1. [第 20 课 · 多模态数据](../courses/required/05-data-eval-align/20-multimodal-data/README.md)
2. [第 21 课 · 多模态评测](../courses/required/05-data-eval-align/21-multimodal-evaluation/README.md)
3. [第 22 课 · 多模态对齐](../courses/required/05-data-eval-align/22-multimodal-alignment/README.md)

**必须做的最小实验**：

- 写一个数据卡：来源、许可、过滤规则、保留率、已知偏差；
- 搭一个 100-300 条小评测集，按题型/分辨率/语言分桶，计算 CI；
- 跑一个 DPO toy 或 LoRA-DPO，比较 win rate、幻觉率、拒答率、长度和延迟；
- 判断失败来自召回、视觉编码、指令遵循还是对齐，不把一切归因于"模型不够大"。

## 5. 方向选修（第 23–41 课，完成 M1-M3 后选 1-2 个）

| 方向 | 推荐顺序 | 全模态工程入口 | 真实任务 |
|---|---|---|---|
| G 生成（23–28） | [23](../courses/electives/01-generation/23-diffusion-models/README.md) → [24](../courses/electives/01-generation/24-vq-autoregressive-generation/README.md) → [25](../courses/electives/01-generation/25-flow-matching-dit/README.md) → [26](../courses/electives/01-generation/26-florence-2/README.md) / [27](../courses/electives/01-generation/27-show-o/README.md) / [28](../courses/electives/01-generation/28-janus/README.md) | 先做 2D toy，再做小图像；不要直接跳到 SD3 代码 | 训练小 DDPM/Flow 模型；跑 VQ tokenizer 重建；比较采样器 |
| A 音频（29–31） | [29](../courses/electives/02-audio/29-speech-recognition/README.md) → [30](../courses/electives/02-audio/30-audio-language-models/README.md) → [31](../courses/electives/02-audio/31-qwen2.5-omni/README.md) | 先手写 mel/STFT 和 CTC，再做音频 LLM | Whisper 转写 WER；Qwen2-Audio 音频问答 |
| V 视频（32–34） | [32](../courses/electives/03-video/32-video-temporal-modeling/README.md) → [33](../courses/electives/03-video/33-video-llava/README.md) → [34](../courses/electives/03-video/34-long-video-understanding/README.md) | 合成运动视频先验证时序结构，再上真实视频 | 视频动作分类；长视频 token 预算对照 |
| R 检索与文档（35–37） | [35](../courses/electives/04-retrieval-doc/35-multimodal-retrieval/README.md) → [36](../courses/electives/04-retrieval-doc/36-colpali/README.md) → [37](../courses/electives/04-retrieval-doc/37-ocr-document-understanding/README.md) | 先 DPR/ColBERT，再文档多向量 | 图文检索；OCR-free 文档字段抽取 |
| E 3D/具身/Agent（38–40） | [38](../courses/electives/05-3d-embodied-agent/38-3d-vision/README.md)、[39](../courses/electives/05-3d-embodied-agent/39-embodied-vla/README.md)、[40](../courses/electives/05-3d-embodied-agent/40-gui-agent/README.md) 任选其一先深入 | 先做离线/沙箱闭环，不碰真实生产系统 | NeRF toy；OpenVLA 离线动作评测；GUI grounding/OSWorld 子集 |
| T 推理（41） | [41](../courses/electives/06-reasoning/41-multimodal-reasoning/README.md) | 先读 V*/CoT 和评测，再做搜索/投票 | 高分辨率视觉搜索；自洽投票准确率-延迟曲线 |

选修的标准不是“都刷完”，而是**在一个方向上有一个能讲清楚、能复现的项目**。
每个方向的课程都给出了知识点讲解（lecture.md）、论文、代码、机制实验和真实任务；不要把 toy 指标当作真实模型性能。

## 6. 两份作品集（收尾）

按 [projects.md](projects.md) 做：

- 项目 A：窄场景 VLM 微调与评测（数据、基线、微调、误差分析、成本）。
- 项目 B：多模态检索问答/推理服务（检索、生成、引用/拒答、服务指标、稳定性）。

完成的证据：仓库、可复跑命令、评测日志、消融表、失败案例、成本（显存/延迟/吞吐）和 1 页报告。
简历上写“指标提升”前，必须能回答：相对谁、在什么数据上、提高多少、成本增加多少。

## 什么时候可以跳过

- 第 01 课（P0）：诊断 ≥80% 且能独立写训练循环，跳过补课，但保留诊断记录。
- 第 12 课（M1 的 BLIP）：如果已熟悉 CLIP 和 LLaVA，可以略读，但必须能解释 Q-Former/Resampler 与简单 projector 的区别。
- 案例库（第 42–64 课）：所有模型家族报告只要求按需挑 2-3 篇；不需要按编号补齐。
- 第 02–06 课（L 组）：如果你已经训练过 LLM 或做过推理优化，可先做每课机制实验自测，不会的再补，不要重上整套。

## 记录方式

在 [PROGRESS.md](../PROGRESS.md) 只记录你实际做过的证据：

- 知识点：能合上 `lecture.md` 复述本课核心公式、结构和数据流；
- 论文：先读 `paper/README.md` 的原始论文详解，再读原文，写 5 句总结 + 问题回答；
- 机制实现：代码路径/commit；
- 真实实验：命令、数据、指标、显存/延迟；
- 消融/失败：至少一个对照和一个失败样例。

不要求把案例库打勾。**没有失败样例和成本数据的项目，不算完成。**
