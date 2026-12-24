# MM7 · OCR 与文档理解：OCR-free、版面与结构化输出

> R · 检索与文档（选修）　｜　选修　｜　主论文：**OCR-free Document Understanding Transformer**

> **提示**：本课的数据合规部分和项目 A（票据字段抽取）接口；不要把真实行业数据上传到外部 API。

## 先修

08 · LLaVA

主线未完成时，先补完 `M1-M3` 对应基础；本课用于方向深入，不要求与主线同时进行。

## 学习入口

- [原理与数据流（先读）](impl/README.md)
- [PyTorch 机制实现（逐行注释）](impl/core.py)
- [可复跑机制实验](impl/run.py)
- [机制实验运行结果](impl/results.md)
- [本地参考代码](code)
- [参考代码来源与许可](code/SOURCES.md)
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

票据、合同、论文和报表是 VLM 落地的高频场景。文档图像包含文字、版面、表格和阅读顺序，单纯 OCR 转文本会丢结构；你需要理解 OCR-free、文本+layout 和授权数据处理的取舍。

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

[返回课程总览](../README.md) · [学习进度](../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：ColPali](../40-colpali/README.md) · [下一站：3D 视觉入门：NeRF、点云、Gaussian Splatting 与 3D-LLM →](../3d-vision/README.md)
