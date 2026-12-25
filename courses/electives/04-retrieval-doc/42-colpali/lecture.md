# 42 · ColPali 知识点与原理讲解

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

回答：ColPali 为什么用页面图像；MaxSim 的 max/sum 分别作用在哪一维；多向量存储与计算多多少；为何逐 token 归一化；对称损失怎么写；RAG 中放召回还是生成。读 ColPali（arXiv:2407.01449）时重点看 MaxSim 公式、训练数据和与 OCR/文本检索基线的比较；读 ColBERT/ColBERTv2 理解 late interaction 的来源与压缩；读第 41 课补 bi-encoder 与评测指标。不要把本课 512 图结果当作真实文档检索指标。读论文时对照：训练 query 是人工问题还是合成 query；候选集大小与负例采样；是否用 OCR 文本作为辅助；是否做 rerank；延迟与索引大小。
