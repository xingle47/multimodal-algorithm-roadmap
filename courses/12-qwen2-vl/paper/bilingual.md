# Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution

> 中英双语精读材料 · 第 12 课 `12-qwen2-vl` · P1 · VLM 家族（扩展阅读）

> 说明：英文摘要来自 arXiv API；中文摘要若标注“机器翻译”则为本地 NMT 输出，否则为仓库整理的中文导读摘要。两者都是摘要/导读级材料，不是论文全文翻译；完整英文原文见本地 `paper.pdf` 或 arXiv。

- **English title:** Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution
- **中文课程:** 第 12 课 · Qwen2-VL
- **Authors:** Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai 等（Qwen Team）
- **Venue / 发表:** arXiv preprint / 技术报告（2024）
- **arXiv:** [2409.12191](https://arxiv.org/abs/2409.12191)
- **Local PDF:** `paper/paper.pdf`（本地已下载，不入 Git）

## 2. Abstract / 摘要

### English Abstract

We present the Qwen2-VL Series, an advanced upgrade of the previous Qwen-VL models that redefines the conventional predetermined-resolution approach in visual processing. Qwen2-VL introduces the Naive Dynamic Resolution mechanism, which enables the model to dynamically process images of varying resolutions into different numbers of visual tokens. This approach allows the model to generate more efficient and accurate visual representations, closely aligning with human perceptual processes. The model also integrates Multimodal Rotary Position Embedding (M-RoPE), facilitating the effective fusion of positional information across text, images, and videos. We employ a unified paradigm for processing both images and videos, enhancing the model's visual perception capabilities. To explore the potential of large multimodal models, Qwen2-VL investigates the scaling laws for large vision-language models (LVLMs). By scaling both the model size-with versions at 2B, 8B, and 72B parameters-and the amount of training data, the Qwen2-VL Series achieves highly competitive performance. Notably, the Qwen2-VL-72B model achieves results comparable to leading models such as GPT-4o and Claude3.5-Sonnet across various multimodal benchmarks, outperforming other generalist models. Code is available at https://github.com/QwenLM/Qwen2-VL .

### 中文摘要

> 机器翻译（本地 MarianMT en→zh），仅供理解，请以英文原文为准。

我们展示了Quen2-VL系列,这是对先前的Quen-VL 模型的高级升级,它重新定义了常规的预定分辨率处理方法。Quen2-VL 引入了虚拟动态分辨率机制,使模型能够将不同分辨率的图像动态处理成不同数量的视觉象征物。这个方法使模型能够产生更高效和准确的视觉表现,与人类感知过程密切配合。这个模型还结合了多式扶轮定位嵌入(M-ROPE),便利了文本、图像和视频之间的定位信息的有效融合。我们采用了处理图像和视频的统一模式,加强了模型的视觉感知能力。为了探索大型多式联运模型的潜力,Quen2-VL调查了大型视觉语言模型(LVLMMs)的缩放法。通过将模型尺寸与2B、8B和72B参数的缩放量和培训数据,Quen2-VLL系列实现了高竞争性的性能。显著的是,Qwen2-V-72B模型在可比较性模型/QQ-VDRM-Q/Q。

## 3. Section Guide / 逐节导读

> 下面用四个阅读环节串起论文；标题是本仓库的阅读框架，不是论文目录的逐字摘录。英文是每节要抓住的问题，中文是连接到本仓库已有解读的提示。

### Problem & Motivation / 问题与动机

**English focus:** Which limitation of prior vision-language systems does the paper target, and why does the problem matter?

**中文解读：** Qwen2-VL 的 dynamic resolution 和 M-RoPE 是后续 Qwen-VL 系列的基础，也代表了“任意分辨率”这条路线。

### Method & Architecture / 方法与架构

**English focus:** Which visual encoder, connector/projector, fusion mechanism, objective and token flow carry the central claim?

**中文解读：** 普通 RoPE 只用一个位置标量。Qwen2-VL 的 M-RoPE 用 `(t, h, w)` 三个坐标，把时间、行、列分别编码进注意力的不同维度段。这样图像 patch 保留二维空间，视频还能包含时间轴。

### Experiments & Evidence / 实验与证据

**English focus:** Which datasets, baselines, metrics and ablations support the claim, and where does the evidence stop?

**中文提示：** 本仓库实际实验指标见第 6 节；论文原始数据集、基线、指标和消融请对照 PDF 与官方代码。

### Limitations & Scope / 局限与范围

**English focus:** What are the compute/data assumptions, failure modes, scope limits and threats to generalization?

**中文提示：** 本仓库与官方完整系统的差异见第 6 节“局限与差异”。

## 4. Key Terms / 关键术语

| English term | 中文 | 说明 |
|---|---|---|
| TMRoPE / M-RoPE | 多模态旋转位置编码 | 在时间、高度、宽度等维度上扩展的旋转位置编码。 |
| visual token | 视觉 token | 图像 patch 或区域经视觉编码器得到的 token。 |
| benchmark | 评测基准 | 用于比较模型能力的固定数据集、指标和协议。 |
| vision-language model (VLM) | 视觉语言模型 | 同时处理视觉与文本输入的模型。 |
| vision encoder | 视觉编码器 | 把图像/视频帧映射成视觉 token 的网络。 |
| projector | 投影器 | 把视觉特征映射到语言模型空间和维度的模块。 |
| contrastive learning | 对比学习 | 拉近正样本、推远负样本的表示学习方式。 |
| zero-shot | 零样本 | 不在目标任务上训练，直接迁移评测。 |

## 5. Method Data Flow / 方法数据流

> 将论文方法映射到本仓库最小实现的数据流（来自 `impl/` 文档和核心代码）。

```text
图像 (B,3,32,32)
  → PatchEmbed(8x8)               (B,16,128)
  → positions: (t=0, h=row, w=col) (B,16,3)
  → MRoPEBlock × 2
      QKV 投影
      Q/K 按 sections=(16,24,24) 分别旋转
      多头注意力
      FFN
  → mean pooling                   (B,128)
  → Linear(128,10)
```

## 6. Results & Limitations / 结果与局限

**Datasets (EN):** CIFAR-10 tiny subset (2048 train / 512 test)

**Metrics (EN):** accuracy, loss

**Mini-lab actual outputs / 本仓库实测输出（节选）:**

```text
final test_loss=1.9527 test_acc=0.3418 elapsed=19.29s
```

**中文结果解读：**

- 34.18% 高于随机 10%，说明 M-RoPE 注意力的数据流成立。
- 由于从头训练、只有 16 个视觉 token、没有 CLS、没有文本 token，结果不高。
- Qwen2-VL 的核心优势还包含动态分辨率、视觉 token 压缩和大规模预训练，不能只归因于 M-RoPE。

**局限与差异 / Limitations & differences：**

- 官方 Qwen2-VL 在 LLM 的注意力里使用 M-RoPE，并有文本/图像/视频 token 的统一位置；
- 本实现只对图像 patch 做 t/h/w 位置，文本用固定 prompt 还没有实现；
- 官方用大规模 LLM 和动态分辨率；本实验用小模型完成分类。

本地官方代码：`courses/12-qwen2-vl/code/Qwen2-VL/`；项目：<https://github.com/QwenLM/Qwen2-VL>。

## 7. Reading Questions / 读后问题

1. dynamic resolution 是怎样把不同长宽比的图像变成动态视觉 token 的？
2. M-RoPE 如何编码文本/图像/视频的位置？
3. Naive Dynamic Resolution 相比固定切图有什么优势与代价？
4. 视频输入如何抽帧、编码和限制 token 数？
5. 动态 token 数对显存和吞吐有什么影响？

## 8. Links / 相关链接

- [本课 README](../README.md)
- [实现说明](../impl/README.md)
- [核心实现](../impl/core.py)
- [运行脚本](../impl/run.py)
- [真实结果](../impl/results.md)
- [论文元数据](README.md)
- [论文原文与中英对照策略](../../../docs/paper-bilingual-policy.md)
- [课程总览](../../README.md)

返回 [课程 README](../README.md) · [课程总览](../../README.md)。
