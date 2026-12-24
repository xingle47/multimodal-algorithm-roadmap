# OCR 与文档理解：OCR-free、版面与结构化输出 · 原始论文详解

- 标题：OCR-free Document Understanding Transformer
- 作者：Geewook Kim 等（Clova AI Research）
- 发表：ECCV 2022（2022）
- arXiv：<https://arxiv.org/abs/2111.15664>
- 本地英文原文：尚未下载（PDF 不提交到 Git；网络恢复后运行 `python scripts/fetch_assets.py --only ocr-document-understanding --papers`）

## 1. 研究背景与问题

文档理解任务包括文档分类、信息抽取、文档视觉问答等。传统流水线先用 OCR 把图像转成文本和坐标，再用规则或模型做下游任务。这条路线的问题有三：第一，OCR 错误会级联，尤其是低质量扫描、复杂版面、手写体和表格；第二，OCR 输出是线性文本，丢失了二维版面、阅读顺序和视觉样式；第三，流水线组件多，部署和维护成本高。另一条路线是“OCR + layout”模型（如 LayoutLM），它需要 OCR 结果和框，仍然依赖 OCR。Donut（Document Understanding Transformer）提出 OCR-free 的端到端方案：输入文档图像，直接用 encoder-decoder Transformer 输出文本或结构化 JSON，不需要 OCR 引擎，也不需要人工设计版面规则。论文要回答的是：能否用一个统一的图像到序列模型完成多种文档理解任务？如何预训练这种模型？如何用任务提示（task prompt）让同一个模型适配分类、解析和问答？论文的答案是：用 Swin Transformer 编码图像、BART 解码文本，配合合成文档预训练（SynthDoG）和任务特定提示，可以在多个文档理解基准上取得好结果。

## 2. 核心贡献

- 提出 Donut：OCR-free 的文档理解 Transformer，输入文档图像，直接输出文本或结构化 JSON，不需要 OCR 和版面分析流水线。
- 设计 encoder-decoder 架构：Swin Transformer 编码图像，BART 解码器生成目标序列，支持分类、信息抽取和文档 VQA 等多种任务。
- 提出 SynthDoG：合成文档生成器，用随机文本、字体、版面、背景和噪声生成大规模预训练数据，减少对真实标注的依赖。
- 使用任务特定提示（task prompt）统一多任务：同一个模型通过不同的提示 token 切换任务，输出格式由提示决定。
- 在 DocVQA、CORD、Ticket、RVL-CDIP 等基准上报告结果，并分析 OCR-free 方案的速度和模型规模优势。

## 3. 方法与结构

Donut 是一个图像到序列的 encoder-decoder。编码器是 Swin Transformer，把文档图像 $I$ 切成 patch 并逐层下采样，得到视觉特征 $M\in\mathbb{R}^{N\times D}$；解码器是 BART 风格的 Transformer，使用交叉注意力读取 $M$，自回归地生成目标序列 $y=(y_1,\dots,y_T)$。训练目标为：

$$
\mathcal{L} = -\sum_{t=1}^{T}\log p_\theta(y_t \mid y_{<t}, I)
$$

其中 $y$ 可以是文档中的全部文本（按阅读顺序）、字段值、分类标签或 VQA 答案。为了让同一个模型处理不同任务，Donut 在解码器输入前加任务提示 token，例如 `<s_docvqa>`、`<s_parse>`、`<s_class>` 等；提示告诉模型当前任务和输出格式。对于信息抽取，输出是结构化 JSON，例如 `{"total": "..."}`；对于分类，输出是类别 token；对于 VQA，输出是答案文本。训练时使用 teacher forcing，把提示和真实前缀送入解码器，预测下一个 token；推理时从提示开始自回归生成。数据流上，文档图像先被缩放到固定尺寸，经 Swin 编码，再由 BART 解码；整个流程不需要 OCR 文本、不需要检测框，也不需要版面规则。论文还讨论了输出序列长度、图像分辨率和预训练数据对效果的影响。与 OCR 流水线相比，Donut 把“读文字”和“理解版面”合并到一个端到端模型中：模型必须自己从像素中学习字符、阅读顺序和字段位置；好处是避免 OCR 误差级联，坏处是需要大量图像-文本对，且生成长文本时可能累积错误。论文用 SynthDoG 生成合成文档来做预训练，使模型在真实标注有限的情况下也能学到文档的视觉和文本规律。

## 4. 数据、训练与实验设置

Donut 的训练分预训练和微调。预训练使用 SynthDoG 生成的合成文档：随机生成文本、字体、字号、颜色、版面、表格、背景和噪声，构造“读取全部文本”等任务，让模型学习文档的视觉-文本对应。微调阶段针对具体任务使用真实数据集：文档分类用 RVL-CDIP，信息抽取用 CORD、Ticket 等，文档 VQA 用 DocVQA 等。每个任务使用对应的任务提示，模型结构不变，只改变提示和输出格式。训练时使用交叉熵损失，teacher forcing；推理时用自回归解码（如 beam search 或 greedy）。基线包括：OCR + 规则/分类器、OCR + LayoutLM 等 layout-aware 模型、以及当时的文档理解模型。评测指标按任务不同：分类用准确率，信息抽取用字段级 F1/精确匹配，VQA 用 ANLS 或准确率。论文还报告了推理速度、模型参数量和不同预训练数据的影响。需要说明，Donut 的 OCR-free 不是“不需要文字监督”：它仍然需要图像-文本对来学习读取，只是把 OCR 模块换成了端到端生成；SynthDoG 的作用是提供大规模合成预训练数据。课程 `impl/` 中的 Seq2SeqOCR 用合成字符图像复现 encoder-decoder 数据流，规模远小于 Donut，不能把 toy 的 exact match 当作论文指标。

## 5. 主要结果与证据

论文报告 Donut 在多个文档理解基准上取得当时领先或接近领先的结果：在 DocVQA 上优于论文比较的 OCR 基线，在 CORD、Ticket 等信息抽取任务上取得高字段级 F1，在 RVL-CDIP 文档分类上也有竞争力。更重要的是，论文报告 Donut 的整体推理速度显著快于 OCR 流水线，模型规模也更小，因为它不需要 OCR 引擎和多个下游组件。消融实验显示：SynthDoG 预训练对低资源任务有帮助；任务提示能让同一个模型适配不同任务；图像分辨率和输出序列长度会影响细粒度文字和长文档的解析；OCR-free 方案在版面复杂、OCR 容易出错的文档上更有优势。论文还展示了定性例子：Donut 可以直接从发票、收据、表单图像中输出结构化字段，而不需要先检测文本框。失败案例包括：极小字体、手写体、复杂表格、长文档和需要外部知识的 VQA；这些场景下 OCR 文本或检索增强仍可能有帮助。总体证据链是“OCR-free 架构—SynthDoG 预训练—任务提示统一多任务—多基准结果—速度优势”，支撑了论文的核心主张。

## 6. 局限与影响

Donut 的局限包括：第一，OCR-free 模型需要大量图像-文本对，真实标注成本高；SynthDoG 的合成数据与真实文档分布有差距，迁移到新领域时需要微调。第二，长文档和复杂表格的输出序列很长，自回归解码容易累积错误，且难以保证结构化输出的合法性。第三，模型的可解释性弱：它直接输出文本/JSON，难以像 OCR 那样定位每个字符的来源；在需要审计的场景，OCR + 框仍有价值。第四，Donut 的预训练和微调依赖任务提示，提示设计和输出格式需要人工约定；跨任务泛化仍有限。第五，论文的评测主要集中在英文文档，中文、多语言和低资源文档需要额外验证。影响方面，Donut 是 OCR-free 文档理解的代表性工作，推动了“文档图像到结构化序列”的端到端范式；后续工作（如 Pix2Struct、Nougat、LayoutLMv3 等）在预训练任务、输出格式和多语言上继续发展。它也提醒工程实践：OCR-free 不是万能的，文档理解需要根据任务选择 OCR、layout 模型或端到端 VLM，并考虑合规、脱敏和人工复核。课程中把 Donut 与 OCR+layout、通用 VLM 放在一起，是为了让读者比较四条路线的误差来源和适用场景。

## 7. 阅读路线与思考题

建议先读摘要和引言，理解 OCR 流水线的误差来源和 Donut 的动机；再读方法部分，画出 Swin encoder、BART decoder、任务提示和输出序列的数据流；然后看 SynthDoG 预训练和微调设置，最后对照 DocVQA、CORD、Ticket、RVL-CDIP 的结果。阅读时把 Donut 与 LayoutLMv3、TrOCR、Pix2Struct、Nougat 对照：LayoutLMv3 需要 OCR 文本和框，TrOCR 做文字识别，Pix2Struct 做屏幕/文档预训练，Nougat 做学术文档解析。思考题：OCR-free 方案为什么能避免 OCR 误差级联？它又引入了哪些新问题？任务提示如何让同一个模型适配分类、抽取和 VQA？SynthDoG 的合成数据为什么有用，又可能带来什么偏差？长文档和表格为什么难？在行业文档中，OCR-free 与 OCR+layout 应该如何取舍？把这些问题与课程 `impl/` 中的 `Seq2SeqOCR`、`ChunkClassifier`、`LayoutRanker` 和 `greedy_decode` 对应起来，观察 teacher forcing、因果 mask 和交叉注意力的作用。扩展阅读见课程 README 的“扩展论文”和“官方资源”。
