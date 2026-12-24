"""Train and evaluate a tiny ColPali MaxSim retrieval model on CIFAR-10."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 归一化、交叉熵

from core import MiniColPali  # 本目录模型


@torch.no_grad()  # 评估不记录梯度
def evaluate(model: MiniColPali, images: torch.Tensor, labels: torch.Tensor, prompt_ids: torch.Tensor, device: torch.device):  # 检索评测
    model.eval()  # 评估模式
    q = model.encode_queries(prompt_ids)  # (10,5,D)
    docs = []  # 收集全部测试文档向量
    for start in range(0, images.size(0), 128):  # 分批编码
        docs.append(model.encode_docs(images[start : start + 128].to(device)))  # (Bd,64,D)
    d = torch.cat(docs, dim=0)  # (512,64,D)
    scores = model.maxsim(q, d) * model.logit_scale.exp()  # (10,512) MaxSim 分数
    labels_dev = labels.to(device)  # 标签上设备
    q2d = (labels_dev[scores.argmax(dim=1)] == torch.arange(10, device=device)).float().mean().item()  # query 检索 doc
    d2q = (scores.argmax(dim=0) == labels_dev).float().mean().item()  # doc 检索 query
    q_mean = F.normalize(q.mean(dim=1), dim=-1)  # 单向量 query 基线
    d_mean = F.normalize(d.mean(dim=1), dim=-1)  # 单向量 doc 基线
    mean_scores = q_mean @ d_mean.T  # (10,512)
    mean_q2d = (labels_dev[mean_scores.argmax(dim=1)] == torch.arange(10, device=device)).float().mean().item()  # 单向量 query→doc
    mean_d2q = (mean_scores.argmax(dim=0) == labels_dev).float().mean().item()  # 单向量 doc→query
    print(f"eval_shapes query={tuple(q.shape)} doc={tuple(d.shape)} scores={tuple(scores.shape)}")  # 输出形状
    return q2d, d2q, mean_q2d, mean_d2q  # 四个指标


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 数据
    if not data_path.exists():  # 检查
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 提示
    payload = torch.load(data_path, weights_only=True)  # 读取
    train_images = payload["train_images"].float() / 255.0  # 转浮点
    test_images = payload["test_images"].float() / 255.0  # 测试
    train_labels = payload["train_labels"]  # 标签
    test_labels = payload["test_labels"]  # 标签
    classes = payload["classes"]  # 类名
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train_images = (train_images - mean) / std  # 标准化
    test_images = (test_images - mean) / std  # 标准化
    class_indices = [torch.nonzero(train_labels == c, as_tuple=False).squeeze(1) for c in range(10)]  # 每类训练下标

    words = ["a", "photo", "of"] + classes  # query 词表
    stoi = {w: i for i, w in enumerate(words)}  # word -> id
    prompt_ids = torch.tensor(  # 10 条固定 query
        [[stoi["a"], stoi["photo"], stoi["of"], stoi["a"], stoi[cls]] for cls in classes], dtype=torch.long  # 每条 query 5 个词 token
    ).to(device)  # (10,5)
    model = MiniColPali(query_vocab_size=len(words), d_model=64, n_heads=4).to(device)  # 模型
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,} query_vocab={len(words)} query_len=5 doc_patches=64")  # 模型信息
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    steps = 500  # 训练步数
    started = time.perf_counter()  # 计时
    for step in range(1, steps + 1):  # 训练循环
        model.train()  # 训练模式
        chosen = torch.cat([  # 每类抽一张图
            class_indices[c][torch.randint(len(class_indices[c]), (1,))] for c in range(10)  # 随机下标
        ])  # (10,)
        images = train_images[chosen].to(device)  # (10,3,32,32)
        scores, query_emb, doc_emb = model(prompt_ids, images)  # (10,10) 分数
        targets = torch.arange(10, device=device)  # 对角线正样本
        loss = 0.5 * (F.cross_entropy(scores, targets) + F.cross_entropy(scores.T, targets))  # 对称 MaxSim 对比损失
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向
        optimizer.step()  # 更新
        if step % 100 == 0:  # 周期性打印
            print(f"step={step:03d} loss={loss.item():.4f} scale={model.logit_scale.exp().item():.3f}")  # 损失和温度
    q2d, d2q, mean_q2d, mean_d2q = evaluate(model, test_images, test_labels, prompt_ids, device)  # 最终检索
    elapsed = time.perf_counter() - started  # 耗时
    print(f"RESULT late_q2d={q2d:.4f} late_d2q={d2q:.4f} mean_q2d={mean_q2d:.4f} mean_d2q={mean_d2q:.4f} elapsed={elapsed:.2f}s")  # 总结
    print(f"storage late_doc_vectors={test_labels.numel() * 64} late_query_vectors={10 * 5} single_doc_vectors={test_labels.numel()} single_query_vectors=10")  # 存储成本


if __name__ == "__main__":  # 直接执行
    main()  # 开始
