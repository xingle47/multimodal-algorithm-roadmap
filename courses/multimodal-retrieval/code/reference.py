# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""多模态检索机制实验：bi-encoder InfoNCE、简化 MaxSim 与 RAG 归因案例。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 导入函数式接口


def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:  # 对最后一维做 L2 归一化
    """把向量缩放到单位长度，温度检索前必须先做。"""  # 函数说明
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)  # 避免除零


def info_nce_from_scores(scores: torch.Tensor, temperature: float) -> torch.Tensor:  # 用相似度矩阵算 InfoNCE
    """scores[i,j] 是 query i 与 doc j 的相似度；对角是正例，其余是 in-batch negatives。"""  # 函数说明
    logits = scores / temperature  # 除以温度控制分布锐度
    labels = torch.arange(scores.size(0), device=scores.device)  # 正例下标就是行号
    return F.cross_entropy(logits, labels)  # 交叉熵即 InfoNCE 损失


def info_nce_loss(query: torch.Tensor, doc: torch.Tensor, temperature: float) -> torch.Tensor:  # 单向量对比检索损失
    """query/doc 形状均为 (B, D)，先归一化再点积。"""  # 函数说明
    q = l2_normalize(query)  # 查询归一化 (B,D)
    d = l2_normalize(doc)  # 文档归一化 (B,D)
    return info_nce_from_scores(q @ d.t(), temperature)  # 相似度矩阵 (B,B)


def maxsim_matrix(query: torch.Tensor, doc: torch.Tensor) -> torch.Tensor:  # 简化 MaxSim 打分矩阵
    """query (B,Lq,D)、doc (C,Ld,D)，每个查询 token 取对文档 token 的最大内积再求和。"""  # 函数说明
    q = l2_normalize(query)  # 查询多向量归一化
    d = l2_normalize(doc)  # 文档多向量归一化
    sim = torch.einsum("bqd,ckd->bcqk", q, d)  # 所有 query/doc/token 组合 (B,C,Lq,Ld)
    return sim.max(dim=3).values.sum(dim=2)  # 先 max 再 sum 得 (B,C)


def make_chunk_corpus(n_docs: int, n_chunks: int, dim: int, n_topics: int, seed: int, noise: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 生成合成文档块集合
    """每个文档含 n_chunks 个块；第 0 块是唯一身份向量，第 1 块携带主题，查询只含第 0 块加噪。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定数据生成种子
    segments = torch.randn(n_docs, n_chunks, dim, generator=generator)  # 随机块 (N,K,D)
    segments = l2_normalize(segments)  # 每块单位化
    topics = torch.randint(0, n_topics, (n_docs,), generator=generator)  # 每个文档的答案主题
    anchors = l2_normalize(torch.randn(n_topics, dim, generator=generator))  # 主题锚点 (T,D)
    topic_vectors = anchors[topics] + 0.3 * torch.randn(n_docs, dim, generator=generator)  # 带噪主题向量
    segments[:, 1, :] = l2_normalize(topic_vectors)  # 第 1 块换成主题向量
    queries = segments[:, 0, :] + noise * torch.randn(n_docs, dim, generator=generator)  # 查询来自唯一块
    queries = l2_normalize(queries)  # 查询单位化
    return segments, queries, topics  # 返回块、查询、主题标签


class BiEncoder(nn.Module):  # 单向量双塔编码器
    """文档块取均值池化后与查询走同一个 MLP，再 L2 归一化。"""  # 类说明
    def __init__(self, dim: int, hidden: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))  # 共享 MLP
    def encode_query(self, query: torch.Tensor) -> torch.Tensor:  # 查询编码
        return l2_normalize(self.net(query))  # (B,D)
    def encode_doc(self, doc: torch.Tensor) -> torch.Tensor:  # 文档编码
        pooled = doc.mean(dim=1)  # 块均值池化 (B,D)
        return l2_normalize(self.net(pooled))  # (B,D)


class MultiVectorEncoder(nn.Module):  # 多向量 late-interaction 编码器
    """逐块过共享 MLP，保留多个归一化向量用于 MaxSim。"""  # 类说明
    def __init__(self, dim: int, hidden: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, dim))  # 逐块 MLP
    def encode_query(self, query: torch.Tensor) -> torch.Tensor:  # 查询编码
        return l2_normalize(self.net(query)).unsqueeze(1)  # (B,1,D) 视为单 token 多向量
    def encode_doc(self, doc: torch.Tensor) -> torch.Tensor:  # 文档编码
        return l2_normalize(self.net(doc))  # (B,K,D)


class ToyReader(nn.Module):  # 简化 RAG 生成器
    """只做主题分类，用来模拟“检索对了但生成错”的 reader。"""  # 类说明
    def __init__(self, input_dim: int, n_topics: int, hidden: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_topics))  # 两层分类头
    def forward(self, features: torch.Tensor) -> torch.Tensor:  # 前向
        return self.net(features)  # (B,n_topics) logits


def train_retriever(model: nn.Module, segments: torch.Tensor, queries: torch.Tensor, kind: str, steps: int, batch: int, lr: float, temperature: float, seed: int) -> list[float]:  # 训练检索器
    """kind='bi' 用池化单向量，kind='multi' 用 MaxSim；每批对角为正例。"""  # 函数说明
    generator = torch.Generator(device=segments.device).manual_seed(seed)  # 固定采样种子
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam 优化器
    losses: list[float] = []  # 记录每步训练损失
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, segments.size(0), (batch,), generator=generator, device=segments.device)  # 批下标
        doc_batch = segments[index]  # (B,K,D)
        query_batch = queries[index]  # (B,D)
        if kind == "bi":  # 单向量分支
            loss = info_nce_loss(model.encode_query(query_batch), model.encode_doc(doc_batch), temperature)  # InfoNCE
        else:  # 多向量分支
            scores = maxsim_matrix(model.encode_query(query_batch), model.encode_doc(doc_batch))  # (B,B) MaxSim
            loss = info_nce_from_scores(scores, temperature)  # InfoNCE
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        losses.append(loss.item())  # 记录标量损失
    return losses  # 返回损失曲线


def train_reader(model: nn.Module, features: torch.Tensor, topics: torch.Tensor, n_topics: int, steps: int, batch: int, lr: float, label_noise: float, seed: int) -> list[float]:  # 训练带标签噪声的 reader
    """标签噪声模拟生成器读错证据，用于构造“检索对但生成错”的案例。"""  # 函数说明
    generator = torch.Generator(device=features.device).manual_seed(seed)  # 固定采样种子
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam 优化器
    losses: list[float] = []  # 记录损失
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, features.size(0), (batch,), generator=generator, device=features.device)  # 批下标
        labels = topics[index].clone()  # 真实主题标签
        flip_mask = torch.rand(batch, generator=generator, device=features.device) < label_noise  # 需要翻转的位置
        random_labels = torch.randint(0, n_topics, (batch,), generator=generator, device=features.device)  # 随机标签
        labels = torch.where(flip_mask, random_labels, labels)  # 注入标签噪声
        loss = F.cross_entropy(model(features[index]), labels)  # 交叉熵
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        losses.append(loss.item())  # 记录损失
    return losses  # 返回损失曲线


@torch.no_grad()  # 评估不需要梯度
def retrieval_scores(model: nn.Module, queries: torch.Tensor, segments: torch.Tensor, kind: str) -> torch.Tensor:  # 计算检索分数矩阵
    """返回 (B,C) 分数矩阵，行是查询、列是候选文档。"""  # 函数说明
    model.eval()  # 评估模式
    docs = model.encode_doc(segments)  # 文档表示
    if kind == "bi":  # 单向量分支
        return model.encode_query(queries) @ docs.t()  # 点积相似度
    return maxsim_matrix(model.encode_query(queries), docs)  # MaxSim 矩阵


def rank_queries(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 由分数矩阵得到名次
    """正例是每行下标对应的文档；返回 1-based 名次与 top1 文档下标。"""  # 函数说明
    ranked = scores.argsort(dim=1, descending=True)  # 每行按分数降序排下标
    target = torch.arange(scores.size(0), device=scores.device)  # 正例下标
    positions = (ranked == target.unsqueeze(1)).float().argmax(dim=1) + 1  # 正例所在位置 (1-based)
    return positions, ranked[:, 0]  # 返回名次与 top1


def metrics_from_ranks(positions: torch.Tensor) -> dict[str, float]:  # 由名次算检索指标
    """R@1、R@5 与 MRR。"""  # 函数说明
    return {"R@1": (positions == 1).float().mean().item(), "R@5": (positions <= 5).float().mean().item(), "MRR": (1.0 / positions.float()).mean().item()}  # 汇总指标


def case_indices(ranks: torch.Tensor, reader_pred: torch.Tensor, topics: torch.Tensor, max_examples: int) -> dict[str, object]:  # 归因案例筛选
    """检索名次为 1 但 reader 答错，以及检索错误的案例。"""  # 函数说明
    retrieval_right = ranks == 1  # 检索是否命中
    gen_wrong = retrieval_right & (reader_pred != topics)  # 命中但答错
    retrieval_wrong = ranks > 1  # 未命中
    return {  # 返回统计与样例索引
        "counts": {"retrieval_right_gen_wrong": int(gen_wrong.sum()), "retrieval_wrong": int(retrieval_wrong.sum())},  # 计数
        "retrieval_right_gen_wrong": gen_wrong.nonzero(as_tuple=True)[0][:max_examples].tolist(),  # 样例下标
        "retrieval_wrong": retrieval_wrong.nonzero(as_tuple=True)[0][:max_examples].tolist(),  # 样例下标
    }  # 结束返回


def storage_mb(n_docs: int, vectors_per_doc: int, dim: int, bytes_per_value: int = 4) -> float:  # 索引存储估算
    """只算文档向量本身，不含模型参数与元数据。"""  # 函数说明
    return n_docs * vectors_per_doc * dim * bytes_per_value / 1e6  # 字节数转 MB


def total_params(model: nn.Module) -> int:  # 统计参数量
    return sum(p.numel() for p in model.parameters())  # 逐个参数累加
