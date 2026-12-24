# 36 · ColPali

> R · 检索与文档（选修）　｜　选修　｜　主论文：**ColPali: Efficient Document Retrieval with Vision Language Models**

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
- [论文原文与阅读提示](paper/README.md)

## 为什么读它

ColPali 不做 OCR、也不做文本解析，直接把文档页图像编码成多向量表示，用 late interaction 做检索；非常贴合后端/检索工程背景。

## 知识点与原理讲解

> 本节内容来自 `lecture.md`；先读原理，再跑机制实验。

## 1. 这课解决什么问题

论文、报表、发票等文档是视觉丰富文档：文字、表格、栏位和版面位置共同承载语义。传统 OCR+文本检索会把页面压成线性文本，丢掉版式与视觉线索，OCR 错误还会级联。ColPali 直接编码页面图像，为每个 patch 保留一个向量，再用 late interaction 的 MaxSim 与查询 token 匹配。本课要理解：为什么不做 OCR、MaxSim 怎么算、多向量多花多少成本、如何训练、在 RAG 里放哪一段。

## 2. 前置知识

- ViT/CNN patch embedding：图像变 token 序列。
- Transformer 编码器：token 间自注意力与位置编码。
- L2 归一化与点积相似度、温度缩放。
- 对比学习与 InfoNCE；对称的 $\mathrm{query}\to\mathrm{doc}$ / $\mathrm{doc}\to\mathrm{query}$ 目标。
- 检索指标 R@1 和索引存储估算。

## 3. 核心概念与公式

设查询有 $L_q$ 个 token，向量 $q_i\in\mathbb{R}^D$；文档页有 $N_d$ 个 patch，向量 $d_j\in\mathbb{R}^D$（本课 $N_d=64$）。各自做 L2 归一化后，MaxSim 分数为：

$$
S(q,d)=\sum_{i=1}^{L_q}\max_{j=1}^{N_d}(q_i\cdot d_j)
$$

直观上，sum 使查询的每个词都必须找到“最像它的一个 patch”，max 允许同一个 patch 被多个词命中；这正是 late interaction 与单向量 cosine 的区别。索引存储：单向量 $N\times D$；多向量 $N\times N_d\times D$。本课 512 张图时 late 文档向量共 32768 个，单向量共 512 个。计算上，MaxSim 要对 $L_q\times N_d$ 的每对 token 做内积，查询越长远重。逐 token 归一化也有明确理由：MaxSim 对 query token 求和，若不归一化，模长大的 token 会主导总分；归一化后每个 query token 的贡献尺度一致。文档 patch 归一化使内积落在 $[-1,1]$，max 与 sum 的范围可预期，训练再用 $\exp(\text{logit\_scale})$ 调节锐度。

训练温度：模型有可学习 $\text{logit\_scale}$，分数乘 $\exp(\text{logit\_scale})$，再由交叉熵驱动。

## 4. 模型结构 / 算法流程与数据流

DocumentEncoder：图像 $(B,3,32,32)$ $\to$ Conv$4\times4$、$\text{stride}=4$ $\to$ $(B,D,8,8)$ $\to$ flatten/transpose $\to$ $(B,64,D)$ $\to$ 加 64 个可学习 patch 位置 $\to$ 1 层 TransformerEncoderLayer（4 头，pre-norm）$\to$ LayerNorm $\to$ F.normalize，得 $(B,64,D)$。

QueryEncoder：5 个词 token（如 “a photo of a {class}”）$\to$ 词 embedding 加位置 embedding $\to$ LayerNorm $\to$ 逐 token L2 归一化 $\to$ $(B,5,D)$。

MiniColPali.maxsim 用 einsum(“qld,knd->qkln”) 得到 $(B_q,B_d,L_q,N_d)$，沿 $n$ 维 max，再沿 $l$ 维 sum，得到 $(B_q,B_d)$。forward 返回 scores、query_emb、doc_emb。一层 Transformer 让每个 patch 能看同页其他 patch 的上下文；位置编码帮助区分左上/右下。真实 ColPali 的视觉 backbone 更深、patch 更多、输入分辨率更高，本课用 64 patch 和 5 词 query 保留核心张量流。

## 5. 训练目标与推理流程

run.py 每步每类抽一张图，共 10 张文档图，配 10 条固定 prompt；score 矩阵为 $(10,10)$，targets 为 arange(10)。对称损失 $L=0.5\cdot\mathrm{CE}(S,\text{targets})+0.5\cdot\mathrm{CE}(S^\top,\text{targets})$，优化器 AdamW lr=2e-3、500 步。推理时把全部候选页编码为 $(512,64,D)$，与 10 条 query 的 $(10,5,D)$ 做 MaxSim，得 $(10,512)$ 分数矩阵，按分数排序。结果：42,113 参数，late $\text{query}\to\text{doc}$ R@1=0.3000、$\text{doc}\to\text{query}$ R@1=0.2871；同一表征做 mean-pool 后 $\text{doc}\to\text{query}$ 为 0.1465。注意 $\text{query}\to\text{doc}$ 的 0.3 只说明“top1 文档属于正确类别”，一类有多张图，不是正确页唯一；这也说明多向量保留细粒度匹配有优势，但仍是 512 图 toy 规模。

## 6. 关键设计取舍与常见误区

不做 OCR 的收益是绕过 OCR 误差、保留版式与视觉元素；代价是视觉编码器要自己“读字”，需要大量图文检索数据，且检索分数不一定能解释为文字匹配。多向量召回强于单向量，但存储约 $N_d$ 倍，MaxSim 和 ANN 检索更贵；真实系统通常先粗召回再精排。多向量索引的代价在 ANN 阶段也体现：每页有 $N_p$ 个向量，查询有 $L_q$ 个 token，需要为每个 query token 找最近邻再聚合；工程上常用候选裁剪、量化或两阶段方案近似 MaxSim。存储估算可用 $N_{\text{docs}}\times N_p\times D\times\text{bytes}$ 直接计算，本课 $512\times64\times64\times4$ 字节约 8.4MB，而单向量约 0.13MB。常见误区：把文档页压成均值向量再宣称 late interaction；把 max 与 sum 的维度弄反（max 在 patch 维，sum 在 query token 维）；忘记逐 token 归一化；在 $\text{doc}\to\text{query}$ 与 $\text{query}\to\text{doc}$ 两个方向上混用指标；用单个类别的命中率代替页级检索。还要注意：真实 ColPali 的视觉 backbone、查询生成和训练数据更复杂，本课没有 PDF 渲染与真实文档索引。另一个误区是把 ColPali 当生成模型：它只输出向量和分数，不生成答案；RAG 中应放在召回/重排段，答案由下游 VLM 或 LLM 基于顶部页面生成并引用页码。

## 7. 与本课机制实验的对应

core.py 提供 DocumentEncoder、QueryEncoder、MiniColPali（encode_queries、encode_docs、maxsim、forward）。run.py 的 evaluate 分批编码测试文档，打印 query=$(10,5,64)$、doc=$(512,64,64)$、scores=$(10,512)$，并实现 mean-pool 对比基线（对 query/doc 的 token 维先平均再归一化）。可做消融：关闭位置编码；把 max 换成 mean；减少 patch 数；去掉 query 词顺序；改变温度；观察 R@1 与存储/延迟。注意训练仅 500 步、10 类，结论应限定在 toy 设定内。

## 8. 自测与论文阅读提示

回答：ColPali 为什么用页面图像；MaxSim 的 max/sum 分别作用在哪一维；多向量存储与计算多多少；为何逐 token 归一化；对称损失怎么写；RAG 中放召回还是生成。读 ColPali（arXiv:2407.01449）时重点看 MaxSim 公式、训练数据和与 OCR/文本检索基线的比较；读 ColBERT/ColBERTv2 理解 late interaction 的来源与压缩；读第 35 课补 bi-encoder 与评测指标。不要把本课 512 图结果当作真实文档检索指标。读论文时对照：训练 query 是人工问题还是合成 query；候选集大小与负例采样；是否用 OCR 文本作为辅助；是否做 rerank；延迟与索引大小。

## 原始论文

- **标题**：ColPali: Efficient Document Retrieval with Vision Language Models
- **作者**：Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, Pierre Colombo
- **发表**：ICLR 2025（2024）
- **arXiv**：[abs/2407.01449](https://arxiv.org/abs/2407.01449)
- **PDF**：[arxiv.org/pdf/2407.01449](https://arxiv.org/pdf/2407.01449)

## 官方资源

- [官方代码（illuin-tech/colpali）](https://github.com/illuin-tech/colpali)
- [官方权重（ColPali v1.3）](https://huggingface.co/vidore/colpali-v1.3)

## 学习仓库与补充资料

- [ColPali 官方仓库](https://github.com/illuin-tech/colpali)
- [ColPali v1.3 模型卡](https://huggingface.co/vidore/colpali-v1.3)

## 读完要能回答

1. ColPali 为什么把文档页当图像而不是先 OCR 成文本？
2. late interaction（MaxSim）如何计算 query token 与文档 patch 的相似度？
3. 多向量检索比单向量检索多付出什么存储/计算成本？
4. 如何训练 ColPali 的检索目标？
5. 在 RAG 系统里，ColPali 适合放在哪一段？

## 机制实验（本地可跑）

实现 MaxSim late interaction loss：query 的每个 token 取与文档 patch 的最大相似度再求和，在小规模合成/开源文档页上验证检索排序。

## 完成标准

- [ ] 能合上论文讲清问题、核心方法、关键实验和局限，并在 notes.md 写出 5 句总结
- [ ] 完成本课机制实现或诊断，留下可复跑的命令、测试或日志
- [ ] 完成机制实验，至少做一个消融/对照，并保存一个失败样例
- [ ] 做一次真实任务（若本课提供），报告指标、显存、延迟或吞吐
- [ ] 在 notes.md 写下 1 个仍未解决的问题和 1 个可迁移到项目的点

## 导航

[返回课程总览](../../../README.md) · [学习进度](../../../../PROGRESS.md) · [本课笔记](notes.md) · [← 上一站：35 · 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用](../35-multimodal-retrieval/README.md) · [下一站：37 · OCR 与文档理解：OCR-free、版面与结构化输出 →](../37-ocr-document-understanding/README.md)
