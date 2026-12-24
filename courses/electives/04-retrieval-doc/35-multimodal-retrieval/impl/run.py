"""比较单向量 bi-encoder 与多向量 MaxSim 检索，并构造简化 RAG 归因案例。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改模块搜索路径
import time  # 计时
from pathlib import Path  # 定位本文件目录
import torch  # 导入 PyTorch
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从同目录导入 core
from core import (  # 导入本目录实现
    BiEncoder,  # 单向量编码器
    MultiVectorEncoder,  # 多向量编码器
    ToyReader,  # 简化 reader
    case_indices,  # 案例筛选
    l2_normalize,  # L2 归一化
    make_chunk_corpus,  # 合成语料
    metrics_from_ranks,  # 指标汇总
    rank_queries,  # 名次计算
    retrieval_scores,  # 分数矩阵
    storage_mb,  # 存储估算
    total_params,  # 参数量
    train_reader,  # 训练 reader
    train_retriever,  # 训练检索器
)  # 结束导入


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选设备
    start = time.perf_counter()  # 开始计时
    dim = 64  # 向量维度
    n_chunks = 8  # 每文档块数
    n_topics = 5  # 答案主题数
    print(f"device={device} seed=0 dim={dim} chunks={n_chunks} topics={n_topics}")  # 打印配置
    seg_train, q_train, topic_train = make_chunk_corpus(384, n_chunks, dim, n_topics, seed=1, noise=0.1)  # 合成训练语料
    seg_eval, q_eval, topic_eval = make_chunk_corpus(128, n_chunks, dim, n_topics, seed=2, noise=0.1)  # 合成评估语料
    seg_train, q_train, topic_train = seg_train.to(device), q_train.to(device), topic_train.to(device)  # 移到设备
    seg_eval, q_eval, topic_eval = seg_eval.to(device), q_eval.to(device), topic_eval.to(device)  # 移到设备
    print(f"train query={tuple(q_train.shape)} docs={tuple(seg_train.shape)} eval query={tuple(q_eval.shape)} docs={tuple(seg_eval.shape)}")  # 打印形状

    bi = BiEncoder(dim, 128).to(device)  # 单向量检索器
    multi = MultiVectorEncoder(dim, 128).to(device)  # 多向量检索器
    print(f"params bi={total_params(bi)} multi={total_params(multi)}")  # 打印参数量
    bi_losses = train_retriever(bi, seg_train, q_train, "bi", steps=300, batch=64, lr=1e-3, temperature=0.07, seed=3)  # 训练单向量
    multi_losses = train_retriever(multi, seg_train, q_train, "multi", steps=300, batch=64, lr=1e-3, temperature=0.07, seed=4)  # 训练多向量
    print(f"loss bi {bi_losses[0]:.4f}->{bi_losses[-1]:.4f} multi {multi_losses[0]:.4f}->{multi_losses[-1]:.4f}")  # 打印 loss 趋势

    bi_scores = retrieval_scores(bi, q_eval, seg_eval, "bi")  # 单向量分数 (B,B)
    multi_scores = retrieval_scores(multi, q_eval, seg_eval, "multi")  # 多向量分数 (B,B)
    bi_ranks, bi_top1 = rank_queries(bi_scores)  # 单向量名次与 top1
    multi_ranks, _ = rank_queries(multi_scores)  # 多向量名次
    bi_metrics = metrics_from_ranks(bi_ranks)  # 单向量指标
    multi_metrics = metrics_from_ranks(multi_ranks)  # 多向量指标
    print(f"bi R@1={bi_metrics['R@1']:.3f} R@5={bi_metrics['R@5']:.3f} MRR={bi_metrics['MRR']:.3f}")  # 单向量结果
    print(f"multi R@1={multi_metrics['R@1']:.3f} R@5={multi_metrics['R@5']:.3f} MRR={multi_metrics['MRR']:.3f}")  # 多向量结果

    single_mb = storage_mb(100000, 1, dim)  # 10 万文档单向量索引
    multi_mb = storage_mb(100000, n_chunks, dim)  # 10 万文档多向量索引
    print(f"storage per 100k docs (fp32): single={single_mb:.1f}MB multi={multi_mb:.1f}MB ratio={multi_mb / single_mb:.1f}x")  # 存储对比

    for sigma in (0.05, 0.5):  # 两种查询噪声做鲁棒性对照
        generator = torch.Generator().manual_seed(11)  # 固定噪声种子
        base = seg_eval[:, 0]  # 真实唯一块
        noise = torch.randn(base.shape, generator=generator).to(device)  # 噪声
        q_noisy = l2_normalize(base + sigma * noise)  # 加噪查询
        bi_noisy, _ = rank_queries(retrieval_scores(bi, q_noisy, seg_eval, "bi"))  # 单向量名次
        multi_noisy, _ = rank_queries(retrieval_scores(multi, q_noisy, seg_eval, "multi"))  # 多向量名次
        print(f"query noise={sigma:.2f} bi_R@1={metrics_from_ranks(bi_noisy)['R@1']:.3f} multi_R@1={metrics_from_ranks(multi_noisy)['R@1']:.3f}")  # 打印对照

    reader = ToyReader(2 * dim, n_topics).to(device)  # 简化生成器
    train_features = torch.cat([q_train, seg_train.mean(dim=1)], dim=1)  # 训练特征 (N,2D)
    reader_losses = train_reader(reader, train_features, topic_train, n_topics, steps=300, batch=64, lr=1e-3, label_noise=0.35, seed=5)  # 训练 reader
    retrieved_docs = seg_eval[bi_top1]  # 单向量检索到的文档 (B,K,D)
    eval_features = torch.cat([q_eval, retrieved_docs.mean(dim=1)], dim=1)  # reader 输入 (B,2D)
    reader_pred = reader(eval_features).argmax(dim=1)  # reader 预测主题
    cases = case_indices(bi_ranks, reader_pred, topic_eval, max_examples=3)  # 归因统计
    print(f"case counts (bi retriever): retrieval_right_gen_wrong={cases['counts']['retrieval_right_gen_wrong']} retrieval_wrong={cases['counts']['retrieval_wrong']}")  # 打印计数
    print(f"reader loss {reader_losses[0]:.4f}->{reader_losses[-1]:.4f}")  # 打印 reader loss
    for index in cases["retrieval_right_gen_wrong"]:  # 展示检索对但生成错样例
        print(f"RIGHT_GEN_WRONG query={index} retrieved={int(bi_top1[index])} gold_topic={int(topic_eval[index])} pred_topic={int(reader_pred[index])}")  # 打印样例
    for index in cases["retrieval_wrong"]:  # 展示检索错样例
        print(f"RETRIEVAL_WRONG query={index} top1={int(bi_top1[index])} rank={int(bi_ranks[index])} gold_topic={int(topic_eval[index])}")  # 打印样例
    print(f"elapsed={time.perf_counter() - start:.2f}s")  # 打印耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
