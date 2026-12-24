# 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`35`
- 阶段/性质：R · 检索与文档（选修） / elective
- 先修：09 · CLIP
- 主论文：**Dense Passage Retrieval for Open-Domain Question Answering**（2020）

## 1. 一句话目标

多模态 RAG 不只是“把图片丢给 VLM”。召回质量、向量归一化、hard negative、rerank、多向量存储和引用证据决定最终答案是否可信。ColPali 是 late interaction 在文档上的一个应用，先补通用检索基础。

## 2. 这节的机制实验做什么

从零实现 bi-encoder 对比检索：L2 normalize、温度、in-batch negatives、InfoNCE；再实现一个简化 MaxSim，比较单向量与多向量检索在合成/小文档集上的 R@1、MRR 和存储成本。构造一个“检索对了但生成错”和“检索错了”的案例各 3 个。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `l2_normalize`：把向量缩放到单位长度，温度检索前必须先做。
- `info_nce_from_scores`：scores[i,j] 是 query i 与 doc j 的相似度；对角是正例，其余是 in-batch negatives。
- `info_nce_loss`：query/doc 形状均为 (B, D)，先归一化再点积。
- `maxsim_matrix`：query (B,Lq,D)、doc (C,Ld,D)，每个查询 token 取对文档 token 的最大内积再求和。
- `make_chunk_corpus`：每个文档含 n_chunks 个块；第 0 块是唯一身份向量，第 1 块携带主题，查询只含第 0 块加噪。
- `BiEncoder`：文档块取均值池化后与查询走同一个 MLP，再 L2 归一化。
- `MultiVectorEncoder`：逐块过共享 MLP，保留多个归一化向量用于 MaxSim。
- `ToyReader`：只做主题分类，用来模拟“检索对了但生成错”的 reader。
- `train_retriever`：kind='bi' 用池化单向量，kind='multi' 用 MaxSim；每批对角为正例。
- `train_reader`：标签噪声模拟生成器读错证据，用于构造“检索对但生成错”的案例。
- `retrieval_scores`：返回 (B,C) 分数矩阵，行是查询、列是候选文档。
- `rank_queries`：正例是每行下标对应的文档；返回 1-based 名次与 top1 文档下标。
- `metrics_from_ranks`：R@1、R@5 与 MRR。
- `case_indices`：检索名次为 1 但 reader 答错，以及检索错误的案例。
- `storage_mb`：只算文档向量本身，不含模型参数与元数据。
- `total_params`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\04-retrieval-doc\35-multimodal-retrieval\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. bi-encoder、cross-encoder、late interaction 的计算成本与召回效果有什么区别？
2. in-batch negatives、hard negatives、distillation 各起什么作用？
3. R@K、MRR、nDCG 分别衡量什么？为什么 R@1 不是唯一指标？
4. 多向量检索的存储成本如何估算？延迟瓶颈在检索还是 VLM 生成？
5. RAG 的引用、拒答和证据不足判断怎样设计？
6. 当检索器与生成器都错误时，怎样定位是召回问题还是生成问题？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
