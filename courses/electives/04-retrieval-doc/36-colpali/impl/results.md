# MiniColPali MaxSim 检索运行结果

## 运行环境

- PyTorch：`2.10.0+cu130`
- 设备：RTX 5090
- 数据：`data/cifar10_tiny.pt`，2048 train / 512 test
- 模型：`MiniColPali(query_vocab_size=13, d_model=64, n_heads=4)`，42,113 参数
- query：10 条词级 prompt，每条约 5 个 token
- 训练：500 steps，每步每类抽一张图，AdamW lr=2e-3
- 评测：512 张测试图作为文档，10 条 query 作查询；MaxSim 分数矩阵 `(10,512)`

## 复现命令

```bash
.venv\Scripts\python scripts\prepare_datasets.py
.venv\Scripts\python courses\electives\04-retrieval-doc\36-colpali\impl\run.py
```

## 实际输出

```text
device=cuda params=42,113 query_vocab=13 query_len=5 doc_patches=64
step=100 loss=2.0171 scale=9.340
step=200 loss=1.7809 scale=9.103
step=300 loss=2.2089 scale=9.163
step=400 loss=1.9181 scale=9.039
step=500 loss=1.6445 scale=8.812
eval_shapes query=(10, 5, 64) doc=(512, 64, 64) scores=(10, 512)
RESULT late_q2d=0.3000 late_d2q=0.2871 mean_q2d=0.3000 mean_d2q=0.1465 elapsed=17.79s
storage late_doc_vectors=32768 late_query_vectors=50 single_doc_vectors=512 single_query_vectors=10
```

## 验证了什么

- 文档被编码成 64 个归一化 patch 向量，query 被编码成 5 个归一化 token 向量；
- MaxSim 成功生成 `(10,512)` 的相似度矩阵；
- late interaction 的 doc→query R@1 为 28.71%，高于同表征 mean-pool 基线的 14.65%；
- late 文档索引需要 32,768 个向量，单向量只需 512 个，说明多向量检索的存储成本；
- 这是 CIFAR 图像上的玩具文档检索，不是真实 PDF 文档或大规模评测。
