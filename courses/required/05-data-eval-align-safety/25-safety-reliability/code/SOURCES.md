# 本课 PyTorch 源码与参考链接

本课没有克隆外部代码仓库。`code/reference.py` 是本课程自写的可读参考实现，不是官方 POPE 代码；`impl/core.py` 与 `impl/run.py` 是本课的机制实验。两者都只依赖 PyTorch 与 Python 标准库，不下载数据或权重。

## 原始论文与官方代码

- [Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355) — Li et al., EMNLP 2023 — arXiv:2305.10355
  - [RUCAIBox/POPE](https://github.com/RUCAIBox/POPE) — 官方代码与数据
  - 官方 README 说明了 POPE 的构建方式：从 COCO 2014 验证集标注或 SEEM 自动分割结果收集真实物体，按 random / popular / adversarial 采样负物体，使用模板 `Is there a {object} in the image?`，默认每张图采样 3 个负物体、默认使用 500 张图像；`evaluate.py` 报告 Accuracy、Precision、Recall、F1 与 Yes ratio。
  - 使用 COCO 图像与标注时需遵守 COCO 数据集条款；官方仓库与数据的许可请以仓库中的 LICENSE 与数据说明为准。
- [Object Hallucination in Image Captioning](https://arxiv.org/abs/1809.02156) — Rohrbach et al., EMNLP 2018 — CHAIR 指标的原论文，也是 POPE 论文的对照。

## 学习链接

- [LLaVA 官方仓库](https://github.com/haotian-liu/LLaVA) — 论文中被 POPE 评测的代表性 LVLM 之一。
- [InstructBLIP / LAVIS 官方仓库](https://github.com/salesforce/LAVIS) — 另一个代表性 LVLM 及视觉指令微调工具链。
- [POPE 论文 arXiv HTML](https://arxiv.org/html/2305.10355v3) — 方便阅读第 5 节的 POPE 流程、指标与结果表。

## 扩展阅读

- [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) — 置信度校准、温度缩放与 ECE 的经典讨论。
- [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500) — 选择性回答/拒答与 risk–coverage 的理论背景。
- [A Survey on Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2402.00253) — LVLM 幻觉的症状、成因、评测与缓解综述。
- [Red Teaming Language Models with Language Models](https://arxiv.org/abs/2202.03286) — 自动化红队的基本思路。
- [Jailbroken: How Does LLM Safety Training Fail?](https://arxiv.org/abs/2307.02483) — 越狱与安全对齐失效的机制分析。
- [MM-SafetyBench](https://arxiv.org/abs/2311.17600) — 多模态大模型安全评测基准。

## `code/reference.py` 说明

- 本课程自写的可读参考实现，与 `impl/core.py` 同源：合成物体存在矩阵 → POPE 风格正负查询 → 小型图像-文本 yes/no 分类器 → accuracy / 幻觉率 / ECE / 温度缩放 / 拒答。
- 与 `impl/core.py` 的差异：`reference.py` 把图像证据与物体查询分别编码成两个向量，再经过带 ReLU 的分类头（这样才能学习“图像证据与查询物体的交互”）；`impl/core.py` 直接拼接证据与 one-hot 后过 MLP。两者都是教学简化。
- 未实现真实图像/LVLM、SEEM 分割、真实 POPE 数据、红队/越狱、偏见与隐私评估；这些属于课程的真实任务（`real_practice`）。
- 许可：参考实现为本课程原创教学代码，可随课程仓库一起阅读与修改；外部链接的资源请遵守各自的许可与使用条款。
