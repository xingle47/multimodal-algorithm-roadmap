# OCR 与文档理解：OCR-free、版面与结构化输出 · 机制实验

> 本文件说明本课 `impl/core.py` 与 `impl/run.py` 的最小机制实验。
> 课程入口：[../README.md](../README.md) ｜ 论文：[../paper/README.md](../paper/README.md) ｜ 真实运行结果：[results.md](results.md)

- 课程代码：`37`
- 阶段/性质：R · 检索与文档（选修） / elective
- 先修：15 · LLaVA
- 主论文：**OCR-free Document Understanding Transformer**（2022）

## 1. 一句话目标

票据、合同、论文和报表是 VLM 落地的高频场景。文档图像包含文字、版面、表格和阅读顺序，单纯 OCR 转文本会丢结构；你需要理解 OCR-free、文本+layout 和授权数据处理的取舍。

## 2. 这节的机制实验做什么

实现一个 OCR-free 的最小 seq2seq：用 PIL 生成随机数字/字母串图像，CNN/ViT 编码，Transformer decoder 自回归输出字符；与“简单分块分类”基线比较 exact match 和字符错误率。再实现按 bbox 做相对位置编码的 layout embedding，观察二维位置是否改善布局顺序任务。

## 3. 数据流与代码入口

- 先读 `core.py`：每个代码行都有中文行尾注释，重点是算子和张量形状。
- 再读 `run.py`：固定 seed，构造小规模数据或合成数据，打印指标和规模。
- 最后看 `results.md`：这是实际运行输出，不是编造的论文指标。

## 4. 核心符号（自动从 core.py 提取）

- `render_strings`：有 PIL 用 PIL，否则用 torch 点阵。
- `make_string_images`：随机采样字符串并渲染，返回图像、字符 id 与原始文本。
- `ids_to_text`：无效 id 用 ? 代替。
- `edit_distance`：用于字符错误率，a/b 为字符 id 序列。
- `exact_match`：每个样本所有字符都对才算命中。
- `character_error_rate`：所有样本的编辑距离之和 / 目标字符总数。
- `scaled_dot_product_attention`：query/key/value 形状 (B,H,L,Dh)，causal 时加因果 mask。
- `MultiHeadAttention`：自带 q/k/v 投影，自注意力时三路输入相同，交叉注意力时 k/v 来自编码器。
- `DecoderLayer`：pre-LN：因果自注意力 + 交叉注意力 + FFN，各带残差。
- `ImageEncoder`：三次 stride=2 卷积把宽度降到 1/8，高度池化掉，得到 token 序列。
- `Seq2SeqOCR`：CNN 编码图像，Transformer decoder 带图像交叉注意力，自回归输出字符。
- `ChunkClassifier`：把图像等宽切成字符格，共享 CNN 后逐格分类，不使用上下文字符关系。
- `train_seq2seq`：teacher forcing：输入 SOS+前 T-1 个字符，预测后 T-1 个字符与最后一个字符。
- `train_chunk_baseline`：每格独立做字符分类。
- `evaluate_ocr`：返回 exact match、字符错误率与预测 id。
- `make_layout_pages`：每页在 cols x rows 格子里随机选 n_boxes 个格子，坐标归一化到 [0,1]。
- `reading_order_ranks`：先按 y 再按 x 排序，返回每个 token 的名次 (0-based)。
- `LayoutRanker`：对任意 token 对 (i,j) 输出 i 是否在 j 前的 logit；mode 控制相对位置特征维度。
- `train_layout_ranker`：对角线的自对不参与损失；标签是 rank_i < rank_j。
- `layout_metrics`：成对准确率、整页顺序全对率、首 token 命中率。
- `total_params`：见代码中的行注释

## 5. 实验设置与结果

见 [results.md](results.md)。运行命令：

```bash
.venv\Scripts\python.exe courses\electives\04-retrieval-doc\37-ocr-document-understanding\impl\run.py
```

## 6. 与原论文/完整实现的差异（必须诚实）

- 这是 CPU/单卡上可复跑的最小机制实验，模型、数据量和训练步数都远小于论文。
- 合成数据、简化网络或 toy 任务只用于检查公式、张量流和对照逻辑，不能当作论文复现或 SOTA 结果。
- 完整复现和真实模型指标见本课 `README.md` 的“真实任务（作品集）”；完成后你自己填写 `results.md` 或 notes。

## 7. 自测问题

1. OCR+规则、文本/layout 双塔、OCR-free、通用 VLM 四条路线的误差来源分别是什么？
2. 为什么文档图像中的阅读顺序和二维位置不能只用一维序列表示？
3. Donut 如何用 decoder 输出结构化 JSON？任务 token 如何切换？
4. OCR 的字符级、字段级和文档级指标各自适合什么场景？
5. 表格和公式为什么特别难？评价时如何处理空格、换行和同义表达？
6. 行业文档的许可证、脱敏和人工复核怎样设计？

## 8. 实验记录

- 环境 / seed / 参数量：
- 关键形状和公式：
- 至少一个失败样例：
- 若把本实验迁移到真实模型，最先要改什么？
