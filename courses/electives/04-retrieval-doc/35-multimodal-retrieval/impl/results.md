# 检索基础与多模态 RAG：Bi-Encoder、Late Interaction 与引用 · 机制实验结果

- 命令：`.venv\Scripts\python.exe courses\electives\04-retrieval-doc\35-multimodal-retrieval\impl\run.py`
- 状态：**通过**
- 实际墙钟时间：21.91s
- PDF/官方大权重：未下载；本实验使用本地小数据或合成数据。

## 实际输出

```text
device=cuda seed=0 dim=64 chunks=8 topics=5
train query=(384, 64) docs=(384, 8, 64) eval query=(128, 64) docs=(128, 8, 64)
params bi=16576 multi=16576
loss bi 3.9248->0.1333 multi 3.2379->0.0819
bi R@1=0.125 R@5=0.297 MRR=0.214
multi R@1=1.000 R@5=1.000 MRR=1.000
storage per 100k docs (fp32): single=25.6MB multi=204.8MB ratio=8.0x
query noise=0.05 bi_R@1=0.156 multi_R@1=1.000
query noise=0.50 bi_R@1=0.008 multi_R@1=0.070
case counts (bi retriever): retrieval_right_gen_wrong=12 retrieval_wrong=112
reader loss 1.6160->1.2359
RIGHT_GEN_WRONG query=2 retrieved=2 gold_topic=4 pred_topic=0
RIGHT_GEN_WRONG query=9 retrieved=9 gold_topic=3 pred_topic=4
RIGHT_GEN_WRONG query=12 retrieved=12 gold_topic=1 pred_topic=0
RETRIEVAL_WRONG query=0 top1=108 rank=23 gold_topic=0
RETRIEVAL_WRONG query=1 top1=106 rank=11 gold_topic=0
RETRIEVAL_WRONG query=3 top1=50 rank=10 gold_topic=2
elapsed=19.77s
```

## 怎么读这些数字

- 这些数字用于检查机制是否正确、对照方向是否符合预期。
- 与论文规模的差异见 `impl/README.md` 第 6 节；不要把 toy 指标写进简历。
