# 37 · OCR 与文档理解：OCR-free、版面与结构化输出

> R · 检索与文档（选修）　｜　选修　｜　主论文：**OCR-free Document Understanding Transformer**

> **提示**：本课的数据合规部分和项目 A（票据字段抽取）接口；不要把真实行业数据上传到外部 API。

## 先修

15 · LLaVA

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [知识点与原理讲解（先读）](lecture.md)
- [机制实验说明（原理与数据流）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

票据、合同、论文和报表是 VLM 落地的高频场景。文档图像包含文字、版面、表格和阅读顺序，单纯 OCR 转文本会丢结构；你需要理解 OCR-free、文本+layout 和授权数据处理的取舍。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

票据、合同、论文和报表里既有文字，也有版面位置、阅读顺序、表格和公式。OCR+规则路线把图像转成文本再解析，能拿到可审计的字符和框，但 OCR 错误会级联，二维结构容易丢失；文本+layout 路线需要 OCR 结果与框；OCR-free 路线用图像到序列的模型直接输出文本/JSON；通用 VLM 灵活但可能幻觉且成本高。本课要能比较四条路线的误差来源，理解读序、结构化输出和行业文档的合规处理。

## 2. 前置知识

- Encoder-decoder、teacher forcing、因果 mask、交叉注意力。
- 序列到序列的交叉熵：逐 token 计算。
- 编辑距离与 CER、exact match。
- 归一化坐标、bbox、相对位置编码。
- 文档评测：字符级、字段级、文档级。

## 3. 核心概念与公式

OCR-free seq2seq：输入图像 $I$，输出字符序列 $y=(y_1,\dots,y_T)$。编码器给 memory $M\in\mathbb{R}^{B\times T_m\times D}$，解码器在第 $t$ 步预测 $p(y_t\mid y_{<t},M)$。训练目标 $L=-\sum_t\log p(y_t\mid y_{<t},I)$。teacher forcing 时把 SOS 加真实前缀 $y_{<t}$ 送入，预测下一个字符；推理时只能使用已生成前缀。

阅读顺序：给定 token 的归一化框 $(x,y)$，按 $y$ 升序、$y$ 相同按 $x$ 升序得到 rank。布局排序器学习成对关系 $p(i\text{ before }j)=\sigma(\mathrm{MLP}([w_i,w_j,e_i,e_j,\mathrm{rel}]))$，其中 $\mathrm{rel}$ 可以是 $dy$，或 $[dx,dy,|dx|,|dy|]$；对角线自对会被 mask 掉。

指标：exact match 指全部字符匹配才为 1；$\mathrm{CER}=\frac{\sum_i\mathrm{Lev}(\mathrm{pred}_i,\mathrm{gold}_i)}{\sum_i\mathrm{len}(\mathrm{gold}_i)}$；字段级按字段精确/模糊匹配；文档级看整页 JSON 是否合法且关键字段正确。表格/公式难在结构嵌套、空格与同义表达，评测前要约定规范化规则（空白、换行、大小写、同义值）。

## 4. 模型结构 / 算法流程与数据流

本课合成 4 字符、16 字符表（0-9A-F）加 SOS，图像 $(N,1,32,128)$，每字符 32 像素。Seq2SeqOCR：ImageEncoder 用三层 $\text{stride}=2$ 卷积把宽度降到 $1/8$，高度平均池化 $\to$ $(B,W',D)$，memory 加位置后进入解码器；解码器为 2 层 DecoderLayer（pre-LN：因果自注意力、交叉注意力读图像、FFN，各带残差），输出 $(B,T,\text{vocab})$。ChunkClassifier 把图像切成字符格，共享 CNN 后逐格分类，不使用上下文字符关系。LayoutRanker 对每页 $N=6$ 个框两两打分，输出 $(P,N,N)$。布局实验不含图像像素，只给词 id 与归一化坐标，因此它能单独检验“二维相对位置”是否比“序列位置”更能预测阅读顺序。

## 5. 训练目标与推理流程

seq2seq 用 teacher forcing：输入 SOS 加 labels[:, :-1]，预测 labels；损失为逐字符 CE。分块基线同样用 CE，但每格独立。seq2seq 推理用 greedy_decode：编码一次，反复取最后位置 argmax 追加。布局任务用 BCE with logits，标签为 rank_i<rank_j，去掉对角线。本课结果：seq2seq exact_match=0.930、CER=0.018；分块基线 exact_match=0.755、CER=0.070。布局消融 mode=none/1d/2d 的成对准确率为 0.483/0.873/1.000。合成字符规整、长度固定，结果只用于验证数据流，不代表真实票据。

## 6. 关键设计取舍与常见误区

OCR+规则透明、易定位错误、可加人工规则，但流程长、版式/表格难、OCR 误差会级联；OCR-free 端到端省掉 OCR，但需要大量标注，可能生成不存在的文本，长输出会累积误差，可解释性弱；layout 双塔通常仍需 OCR，但能注入位置；通用 VLM 泛化强但输出不稳定。常见误区：把文档当一维文本；只看字符准确率不看字段级；exact match 对空格/换行/同义表达过严；忽略读序和二维位置；用同模板训练与测试造成虚高；把生成的 JSON 直接当真实业务数据而不做校验。行业文档还要处理许可证、脱敏、数据不出境和人工复核，不要把真实票据上传到外部 API。

## 7. 与本课机制实验的对应

core.py 包含 render_strings（PIL/点阵回退）、make_string_images、ids_to_text、edit_distance、exact_match、character_error_rate、scaled_dot_product_attention、MultiHeadAttention、DecoderLayer、ImageEncoder、Seq2SeqOCR、ChunkClassifier、train_seq2seq、train_chunk_baseline、evaluate_ocr、make_layout_pages、reading_order_ranks、LayoutRanker、train_layout_ranker、layout_metrics。run.py 用 900/200 条样本、600 步比较 seq2seq 与分块，再做 none/1d/2d 位置消融。可复跑的对照：换输出长度、加噪声、改变 margin/cell、去掉 causal mask、把 2D 特征换成 1D，观察 CER 与 exact match 的变化。

## 8. 自测与论文阅读提示

回答：四条路线的误差来源；为什么阅读顺序和二维位置不能只用一维序列；Donut 如何用 decoder 输出结构化 JSON、任务 token 如何切换；字符/字段/文档指标各自适用什么场景；表格公式为何难；行业数据如何合规。阅读 Donut（arXiv:2111.15664）时重点看 encoder-decoder 结构与预训练任务、输出格式；配套读 LayoutLMv3（2204.08387）、TrOCR（2109.10282）、Pix2Struct（2210.03347）、Nougat（2308.13418）和 DocVQA（2007.00398）。读论文时把 OCR-free 与 OCR+layout 的误差来源分开记。

## 原始论文

- **标题**：OCR-free Document Understanding Transformer
- **作者**：Geewook Kim 等（Clova AI Research）
- **发表**：ECCV 2022（2022）
- **arXiv**：[abs/2111.15664](https://arxiv.org/abs/2111.15664)
- **PDF**：[arxiv.org/pdf/2111.15664](https://arxiv.org/pdf/2111.15664)

## 扩展论文

- [LayoutLMv3: Pre-training for Document AI with Unified Text and Image Masking (2204.08387)](https://arxiv.org/abs/2204.08387)
- [TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models (2109.10282)](https://arxiv.org/abs/2109.10282)
- [Pix2Struct: Screenshot Parsing as Pretraining for Visual Language Understanding (2210.03347)](https://arxiv.org/abs/2210.03347)
- [Nougat: Neural Optical Understanding for Academic Documents (2308.13418)](https://arxiv.org/abs/2308.13418)
- [DocVQA: A Dataset for VQA on Document Images (2007.00398)](https://arxiv.org/abs/2007.00398)

## 官方资源

- [Donut 官方仓库](https://github.com/clovaai/donut)
- [LayoutLMv3 官方仓库](https://github.com/microsoft/unilm/tree/master/layoutlmv3)

## 学习仓库与补充资料

- [TrOCR 官方仓库](https://github.com/microsoft/unilm/tree/master/trocr)
- [Hugging Face Donut 文档](https://huggingface.co/docs/transformers/model_doc/donut)
- [Pix2Struct](https://github.com/google-research/pix2struct)

## 读完要能回答

1. OCR+规则、文本/layout 双塔、OCR-free、通用 VLM 四条路线的误差来源分别是什么？
2. 为什么文档图像中的阅读顺序和二维位置不能只用一维序列表示？
3. Donut 如何用 decoder 输出结构化 JSON？任务 token 如何切换？
4. OCR 的字符级、字段级和文档级指标各自适合什么场景？
5. 表格和公式为什么特别难？评价时如何处理空格、换行和同义表达？
6. 行业文档的许可证、脱敏和人工复核怎样设计？

## 机制实验（本地可跑）

实现一个 OCR-free 的最小 seq2seq：用 PIL 生成随机数字/字母串图像，CNN/ViT 编码，Transformer decoder 自回归输出字符；与“简单分块分类”基线比较 exact match 和字符错误率。再实现按 bbox 做相对位置编码的 layout embedding，观察二维位置是否改善布局顺序任务。

## 真实任务（作品集）

准备 30-50 张中文票据/报表，脱敏后比较 OCR+规则、Donut/Qwen/InternVL 的结构化抽取；按字段类型分桶统计准确率，记录 10 个失败样例、推理时延和显存，写清数据合规。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：36 · ColPali](../36-colpali/README.md) · [下一站：38 · 3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM →](../../05-3d-embodied-agent/38-3d-vision/README.md)
