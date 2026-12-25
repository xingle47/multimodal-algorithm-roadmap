"""Readable reference implementation for the POPE-style probe in this lesson.

This is NOT the official POPE code. It is a compact, self-contained version of
the mechanism: synthetic object annotations -> POPE yes/no queries -> tiny
image-text yes/no classifier -> accuracy / hallucination / ECE / selective
abstention. Everything is synthetic and runs on CPU in a few seconds.

Compared with ``impl/core.py``, this file encodes image evidence and the object
query with two separate small towers, which is closer to a VLM readout. The
training data and metrics are otherwise deliberately simple.
"""

from __future__ import annotations  # 延迟类型注解求值

import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络组件
from torch.nn import functional as F  # 导入 cross_entropy 等函数

PROMPT_TEMPLATE = "Is there a {object} in the image?"  # POPE 使用的提问模板


def generate_images(n_images: int = 600, n_objects: int = 8, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:  # 生成合成图像：物体存在矩阵与带噪视觉证据
    """Return a (N,K) boolean presence matrix and a (N,K) noisy evidence matrix."""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定数据采样种子
    scene_priors = torch.tensor(  # 3 类场景中每个物体的出现概率（行=场景，列=物体）
        [  # 场景概率表
            [0.80, 0.70, 0.55, 0.15, 0.10, 0.20, 0.05, 0.10],  # 餐桌场景
            [0.20, 0.15, 0.10, 0.60, 0.70, 0.45, 0.10, 0.20],  # 客厅场景
            [0.25, 0.20, 0.15, 0.20, 0.30, 0.40, 0.60, 0.70],  # 书房场景
        ],  # 结束场景概率表
        dtype=torch.float32,  # 浮点概率
    )  # 结束 tensor
    scenes = torch.randint(scene_priors.shape[0], (n_images,), generator=generator)  # 每张图随机选场景
    probs = scene_priors[scenes]  # (N,K) 物体出现概率
    presence = torch.bernoulli(probs, generator=generator).bool()  # (N,K) 独立采样
    empty = presence.sum(dim=1) == 0  # 找出没有任何物体的图
    if bool(empty.any()):  # 保证每张图至少有一个物体
        presence[empty, probs[empty].argmax(dim=1)] = True  # 补上概率最高的物体
    evidence = 0.28 + 0.44 * presence.float()  # 物体存在时证据均值高，不存在时均值低
    evidence = evidence + 0.24 * torch.randn(n_images, n_objects, generator=generator)  # 加视觉噪声
    return presence, evidence.clamp(0.0, 1.0)  # 返回存在矩阵与证据


def corpus_statistics(presence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 从物体存在矩阵估计频率和条件共现
    frequency = presence.float().mean(dim=0)  # 每个物体的出现频率
    counts = presence.float().T @ presence.float()  # (K,K) 共现计数
    cooccurrence = counts / counts.diagonal().clamp(min=1.0).unsqueeze(1)  # P(b|a)
    return frequency, cooccurrence  # 返回频率与条件共现


def make_queries(presence: torch.Tensor, strategy: str = "random", n_per_image: int = 2, seed: int = 0, frequency: torch.Tensor | None = None, cooccurrence: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 构造 POPE 风格的正/负查询
    """Return (image_index, object_index, label) tensors for one negative strategy."""  # 函数说明
    if strategy not in ("random", "popular", "adversarial"):  # 检查策略
        raise ValueError(f"unknown strategy: {strategy}")  # 非法策略报告错误
    if frequency is None or cooccurrence is None:  # 没有外部统计量时就地估计
        frequency, cooccurrence = corpus_statistics(presence)  # 用当前存在矩阵估计频率/共现
    positive_generator = torch.Generator().manual_seed(seed)  # 正问题专用随机数发生器
    negative_generator = torch.Generator().manual_seed(seed + 1)  # 负问题专用随机数发生器
    rows, objects, labels = [], [], []  # 保存图像索引、物体索引、标签
    for image_index in range(presence.shape[0]):  # 遍历每张图
        present = presence[image_index].nonzero(as_tuple=True)[0]  # 图中真实存在的物体
        absent = (~presence[image_index]).nonzero(as_tuple=True)[0]  # 图中不存在的物体
        count = min(n_per_image, int(present.numel()))  # 正问题数量
        if count > 0:  # 至少有一个正问题
            chosen = present[torch.randperm(int(present.numel()), generator=positive_generator)[:count]]  # 随机选正物体
            rows.extend([image_index] * len(chosen))  # 重复图像索引
            objects.extend(chosen.tolist())  # 记录物体索引
            labels.extend([1] * len(chosen))  # 正问题标签为 1
        count = min(n_per_image, int(absent.numel()))  # 负问题数量
        if count == 0:  # 没有负物体可用
            continue  # 跳到下一张图
        if strategy == "popular":  # 流行负采样
            chosen = absent[torch.argsort(frequency[absent], descending=True)[:count]]  # 按频率取最常见的缺席物体
        elif strategy == "adversarial":  # 对抗负采样
            score = cooccurrence[present].mean(dim=0)  # 与图中物体的平均条件共现
            chosen = absent[torch.argsort(score[absent], descending=True)[:count]]  # 取共现最强的缺席物体
        else:  # 随机负采样
            chosen = absent[torch.randperm(int(absent.numel()), generator=negative_generator)[:count]]  # 均匀随机抽
        rows.extend([image_index] * len(chosen))  # 重复图像索引
        objects.extend(chosen.tolist())  # 记录物体索引
        labels.extend([0] * len(chosen))  # 负问题标签为 0
    return torch.tensor(rows), torch.tensor(objects), torch.tensor(labels)  # 转成张量


class TinyImageTextReadout(nn.Module):  # 图像证据与物体查询分别编码后的二分类读出器
    def __init__(self, n_objects: int, dim: int = 32) -> None:  # 构造两个小塔与分类头
        super().__init__()  # 注册子模块
        self.image_encoder = nn.Sequential(nn.Linear(n_objects, dim), nn.ReLU())  # 图像证据编码器
        self.object_embedding = nn.Embedding(n_objects, dim)  # 物体查询嵌入
        self.classifier = nn.Sequential(  # 拼好后先过一层非线性头，才能学到图像与查询的交互
            nn.Linear(2 * dim, dim),  # (2*dim) -> dim
            nn.ReLU(),  # 非线性，允许“图像证据 × 查询物体”的交互
            nn.Linear(dim, 2),  # dim -> no/yes 两个 logit
        )  # 结束分类头

    def forward(self, evidence: torch.Tensor, objects: torch.Tensor) -> torch.Tensor:  # 前向传播
        image_repr = self.image_encoder(evidence)  # (M,dim) 图像表示
        object_repr = self.object_embedding(objects)  # (M,dim) 物体表示
        return self.classifier(torch.cat([image_repr, object_repr], dim=-1))  # (M,2) logits


def probe_metrics(prob_yes: torch.Tensor, labels: torch.Tensor) -> tuple[float, float, float]:  # 计算 accuracy、幻觉率与 yes 比例
    predicted = (prob_yes >= 0.5).long()  # 二分类预测
    accuracy = (predicted == labels).float().mean().item()  # 准确率
    hallucination = predicted[labels == 0].float().mean().item()  # 负问题上的 yes 比例
    yes_rate = predicted.float().mean().item()  # 全部回答中的 yes 比例
    return accuracy, hallucination, yes_rate  # 返回三个指标


def expected_calibration_error(prob_yes: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:  # 二分类 ECE
    confidence = torch.maximum(prob_yes, 1.0 - prob_yes)  # 置信度
    correct = ((prob_yes >= 0.5).long() == labels).float()  # 是否正确
    edges = torch.linspace(0.0, 1.0, n_bins + 1)  # 分箱边界
    value = 0.0  # 累加器
    for bin_index in range(n_bins):  # 遍历每个箱
        if bin_index == n_bins - 1:  # 最后一箱含右端点
            mask = (confidence >= edges[bin_index]) & (confidence <= edges[bin_index + 1])  # 掩码
        else:  # 其他箱左闭右开
            mask = (confidence >= edges[bin_index]) & (confidence < edges[bin_index + 1])  # 掩码
        if bool(mask.any()):  # 非空箱才计算
            value += float(mask.float().mean()) * float((correct[mask].mean() - confidence[mask].mean()).abs())  # 加权绝对误差
    return value  # 返回 ECE


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:  # 在校准集上网格搜索温度
    best_temperature = 1.0  # 默认不缩放
    best_nll = float("inf")  # 默认 NLL 无穷大
    for temperature in torch.linspace(0.2, 5.0, 49):  # 候选温度
        nll = float(F.cross_entropy(logits / temperature, labels))  # 缩放后的 NLL
        if nll < best_nll:  # 找到更优
            best_nll = nll  # 更新最优 NLL
            best_temperature = float(temperature)  # 更新最优温度
    return best_temperature  # 返回温度


def selective_metrics(prob_yes: torch.Tensor, labels: torch.Tensor, threshold: float = 0.8) -> tuple[float, float]:  # 返回 coverage 与选择性准确率
    keep = torch.maximum(prob_yes, 1.0 - prob_yes) >= threshold  # 置信度足够才回答
    correct = ((prob_yes >= 0.5).long() == labels).float()  # 是否正确
    coverage = keep.float().mean().item()  # 覆盖率
    selective_accuracy = correct[keep].mean().item() if bool(keep.any()) else float("nan")  # 已回答样本上的准确率
    return coverage, selective_accuracy  # 返回两项指标


def main() -> None:  # 最小可运行示例
    torch.manual_seed(0)  # 固定模型初始化种子
    n_objects = 8  # 物体数量
    train_presence, train_evidence = generate_images(n_images=800, n_objects=n_objects, seed=1)  # 训练图
    eval_presence, eval_evidence = generate_images(n_images=200, n_objects=n_objects, seed=2)  # 评估图
    frequency, cooccurrence = corpus_statistics(train_presence)  # 用训练集估计频率/共现

    rows, objects, labels = make_queries(train_presence, "random", 2, seed=3, frequency=frequency, cooccurrence=cooccurrence)  # 随机负问题的训练集
    model = TinyImageTextReadout(n_objects)  # 小模型
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)  # 优化器
    for _ in range(300):  # 全批量训练
        logits = model(train_evidence[rows], objects)  # 前向 (M,2)
        loss = F.cross_entropy(logits, labels)  # 交叉熵
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
    print(f"train_loss={loss.item():.4f}")  # 打印最终训练损失

    model.eval()  # 评估模式
    outputs = {}  # 保存各策略的测试 logits
    with torch.no_grad():  # 关闭梯度
        for strategy in ("random", "popular", "adversarial"):  # 遍历三种负采样
            rows, objects, labels = make_queries(eval_presence, strategy, 2, seed=4, frequency=frequency, cooccurrence=cooccurrence)  # 评估查询
            logits = model(eval_evidence[rows], objects)  # 前向
            prob_yes = torch.softmax(logits, dim=-1)[:, 1]  # yes 概率
            accuracy, hallucination, yes_rate = probe_metrics(prob_yes, labels)  # 三项指标
            print(f"{strategy:>11s} n={labels.numel()} acc={accuracy:.4f} hallucination={hallucination:.4f} yes_rate={yes_rate:.4f}")  # 打印
            outputs[strategy] = (logits, labels, prob_yes, rows)  # 保存结果

    random_logits, random_labels, _, random_rows = outputs["random"]  # 用 random 集做校准/拒答复例
    calibration = random_rows < 100  # 前一半图作为校准集
    test = ~calibration  # 后一半图作为测试集
    temperature = fit_temperature(random_logits[calibration], random_labels[calibration])  # 拟合温度
    prob_yes = torch.softmax(random_logits[test], dim=-1)[:, 1]  # 测试集 yes 概率
    scaled_prob_yes = torch.softmax(random_logits[test] / temperature, dim=-1)[:, 1]  # 缩放后概率
    before = expected_calibration_error(prob_yes, random_labels[test])  # 缩放前 ECE
    after = expected_calibration_error(scaled_prob_yes, random_labels[test])  # 缩放后 ECE
    print(f"temperature={temperature:.3f} ece_before={before:.4f} ece_after={after:.4f}")  # 打印校准结果
    coverage, selective_accuracy = selective_metrics(prob_yes, random_labels[test])  # 拒答指标
    print(f"refusal@0.8 coverage={coverage:.4f} selective_accuracy={selective_accuracy:.4f}")  # 打印拒答指标
    print("prompt template:", PROMPT_TEMPLATE)  # 展示 POPE 模板


if __name__ == "__main__":  # 只有直接运行脚本时才执行
    main()  # 运行示例
