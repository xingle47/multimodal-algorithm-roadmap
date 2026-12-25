"""Synthetic POPE-style object-hallucination probing used by this lesson.

An "image" here is a synthetic object-presence vector, not real pixels. The
file provides data generation, a tiny image-text yes/no classifier and the
threshold-free metrics used by the exercise.
"""

from __future__ import annotations  # 延迟类型注解求值，避免运行期解析前向引用
import torch  # 导入 PyTorch 主包
from torch import nn  # 导入 nn.Module 等网络组件
from torch.nn import functional as F  # 导入 one_hot、softmax、cross_entropy 等函数

OBJECT_NAMES = (  # 本课合成世界的 12 个物体名称
    "cup",  # 0 杯子
    "plate",  # 1 盘子
    "fork",  # 2 叉子
    "knife",  # 3 刀
    "bottle",  # 4 瓶子
    "chair",  # 5 椅子
    "table",  # 6 桌子
    "dog",  # 7 狗
    "cat",  # 8 猫
    "book",  # 9 书
    "laptop",  # 10 笔记本电脑
    "phone",  # 11 手机
)  # 结束物体名称元组

SCENE_PRIORS = torch.tensor(  # 行是场景，列是 12 个物体在该场景中的出现概率
    [  # 外层列表包含 4 个场景行
        [0.78, 0.75, 0.58, 0.52, 0.55, 0.25, 0.60, 0.04, 0.03, 0.08, 0.04, 0.06],  # 餐桌场景
        [0.32, 0.08, 0.04, 0.04, 0.18, 0.55, 0.55, 0.48, 0.38, 0.36, 0.22, 0.30],  # 客厅场景
        [0.38, 0.04, 0.03, 0.03, 0.28, 0.48, 0.45, 0.05, 0.03, 0.65, 0.55, 0.36],  # 书房场景
        [0.70, 0.64, 0.48, 0.50, 0.66, 0.30, 0.55, 0.04, 0.03, 0.07, 0.03, 0.05],  # 厨房场景
    ],  # 结束 4 个场景行
    dtype=torch.float32,  # 用 float32 便于按概率抽样
)  # 结束场景先验表


def sample_presence(generator: torch.Generator, n_images: int, scene_priors: torch.Tensor) -> torch.Tensor:  # 采样 N 张合成图的物体出现矩阵
    n_scenes, num_objects = scene_priors.shape  # 场景数与物体数 K
    scene_ids = torch.randint(0, n_scenes, (n_images,), generator=generator)  # 每张图随机选一个场景
    probs = scene_priors[scene_ids]  # (N,K) 每张图每个物体的出现概率
    presence = torch.bernoulli(probs, generator=generator).bool()  # (N,K) 独立 Bernoulli 抽样
    empty = presence.sum(dim=1) == 0  # 找出一个物体都没有的图
    if bool(empty.any()):  # 极少数情况需要补齐，保证每张图至少有一个物体
        best = probs[empty].argmax(dim=1)  # 选该场景下概率最高的物体
        presence[empty, best] = True  # 写入布尔矩阵
    return presence  # 返回 (N,K) 布尔张量


def sample_evidence(presence: torch.Tensor, generator: torch.Generator, present_mean: float = 0.72, absent_mean: float = 0.28, noise: float = 0.24) -> torch.Tensor:  # 模拟弱视觉编码器给出的物体证据
    n_images, num_objects = presence.shape  # 取出形状
    means = absent_mean + (present_mean - absent_mean) * presence.float()  # 有物体时均值高，没有时均值低
    evidence = means + noise * torch.randn((n_images, num_objects), generator=generator)  # 加高斯噪声模拟不可靠的视觉接地
    return evidence.clamp(0.0, 1.0)  # 把证据分数限制在 [0,1]


def _query_dict(image_rows: list[int], object_cols: list[int], label: int) -> dict[str, torch.Tensor]:  # 把查询列表打包成张量字典
    return {  # 返回查询字典
        "image": torch.tensor(image_rows, dtype=torch.long),  # (M,) 图像编号
        "object": torch.tensor(object_cols, dtype=torch.long),  # (M,) 被问到的物体编号
        "label": torch.full((len(image_rows),), label, dtype=torch.long),  # (M,) 标签，1=存在、0=不存在
    }  # 结束字典


def sample_positive_queries(presence: torch.Tensor, per_image: int, generator: torch.Generator) -> dict[str, torch.Tensor]:  # 从真实存在的物体里采样“是”问题
    image_rows: list[int] = []  # 结果里的图像编号
    object_cols: list[int] = []  # 结果里的物体编号
    for row in range(presence.shape[0]):  # 遍历每张图
        present = presence[row].nonzero(as_tuple=True)[0]  # 该图真实存在的物体
        count = min(per_image, int(present.numel()))  # 每张图最多问 per_image 个
        if count == 0:  # 没有物体就跳过
            continue  # 处理下一张图
        chosen = present[torch.randperm(int(present.numel()), generator=generator)[:count]]  # 随机选 count 个物体
        for obj in chosen.tolist():  # 逐个对象写入列表
            image_rows.append(row)  # 记录图像编号
            object_cols.append(int(obj))  # 记录物体编号
    return _query_dict(image_rows, object_cols, 1)  # label=1 表示物体存在


def sample_negative_queries(presence: torch.Tensor, per_image: int, strategy: str, frequency: torch.Tensor, cooccurrence: torch.Tensor, generator: torch.Generator) -> dict[str, torch.Tensor]:  # 按 POPE 的三种策略采样“否”问题
    if strategy not in ("random", "popular", "adversarial"):  # 只支持三种采样策略
        raise ValueError(f"unknown strategy: {strategy}")  # 非法策略直接报错
    image_rows: list[int] = []  # 图像编号
    object_cols: list[int] = []  # 物体编号
    for row in range(presence.shape[0]):  # 遍历每张图
        present = presence[row].nonzero(as_tuple=True)[0]  # 图中存在的物体
        absent = (~presence[row]).nonzero(as_tuple=True)[0]  # 图中不存在的物体
        count = min(per_image, int(absent.numel()))  # 最多问 per_image 个负物体
        if count == 0:  # 没有负物体就跳过
            continue  # 处理下一张图
        if strategy == "random":  # 随机采样：从所有不在图中的物体里随机抽
            order = torch.randperm(int(absent.numel()), generator=generator)[:count]  # 随机取 count 个位置
            chosen = absent[order]  # 映射回物体编号
        elif strategy == "popular":  # 流行采样：优先选训练集中最常见的物体
            ranking = torch.argsort(frequency[absent], descending=True)  # 按训练集出现频率降序排序
            chosen = absent[ranking[:count]]  # 取最流行的 count 个
        else:  # 对抗采样：优先选与图中物体共现最强的物体
            scores = cooccurrence[present].mean(dim=0)  # 给定图中物体后每个物体的平均条件共现
            ranking = torch.argsort(scores[absent], descending=True)  # 按共现分数降序排序
            chosen = absent[ranking[:count]]  # 取最“像会出现”的 count 个
        for obj in chosen.tolist():  # 逐个对象写入列表
            image_rows.append(row)  # 记录图像编号
            object_cols.append(int(obj))  # 记录物体编号
    return _query_dict(image_rows, object_cols, 0)  # label=0 表示物体不存在


def concat_query_sets(*query_sets: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:  # 把多个查询字典拼接为一个
    return {  # 返回拼接后的字典
        "image": torch.cat([qs["image"] for qs in query_sets]),  # 图像编号按顺序拼接
        "object": torch.cat([qs["object"] for qs in query_sets]),  # 物体编号按顺序拼接
        "label": torch.cat([qs["label"] for qs in query_sets]),  # 标签按顺序拼接
    }  # 结束字典


def build_features(evidence: torch.Tensor, queries: dict[str, torch.Tensor]) -> torch.Tensor:  # 把图像证据和查询拼成分类器输入
    image_features = evidence[queries["image"]]  # (M,K) 按查询索引取图像证据
    query_features = F.one_hot(queries["object"], num_classes=evidence.shape[1]).float()  # (M,K) 查询物体的 one-hot
    return torch.cat([image_features, query_features], dim=1)  # (M,2K) 拼成输入特征


class TinyYesNoClassifier(nn.Module):  # 极小的“图像-文本”二分类器，模拟 VLM 的 yes/no 判别头
    def __init__(self, num_objects: int, hidden: int = 64) -> None:  # 构造网络
        super().__init__()  # 注册子模块
        self.net = nn.Sequential(  # 三层 MLP
            nn.Linear(2 * num_objects, hidden),  # (2K) 维映射到 H 维
            nn.ReLU(),  # 非线性
            nn.Linear(hidden, hidden // 2),  # H 维映射到 H/2 维
            nn.ReLU(),  # 非线性
            nn.Linear(hidden // 2, 2),  # (H/2) -> 2 个 logit
        )  # 结束 Sequential

    def forward(self, features: torch.Tensor) -> torch.Tensor:  # features 形状为 (M,2K)
        return self.net(features)  # 返回 (M,2) 的 no/yes logits


def binary_metrics(prob_yes: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:  # 计算二分类与幻觉指标
    prediction = (prob_yes >= 0.5).long()  # 以 0.5 为阈值得到 yes/no 预测
    tp = int(((prediction == 1) & (labels == 1)).sum())  # 真阳性：有且答有
    fp = int(((prediction == 1) & (labels == 0)).sum())  # 假阳性：没有却答有
    fn = int(((prediction == 0) & (labels == 1)).sum())  # 假阴性：有却答没有
    tn = int(((prediction == 0) & (labels == 0)).sum())  # 真阴性：没有且答没有
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0  # 精确率
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # 召回率
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0  # F1 分数
    return {  # 返回指标字典
        "accuracy": (tp + tn) / (tp + fp + fn + tn),  # 准确率
        "precision": precision,  # 精确率
        "recall": recall,  # 召回率
        "f1": f1,  # F1 分数
        "hallucination_rate": fp / (fp + tn) if (fp + tn) > 0 else 0.0,  # 负问题中答“有”的比例
        "yes_rate": (tp + fp) / (tp + fp + fn + tn),  # 所有回答中答“有”的比例
    }  # 结束字典


def expected_calibration_error(prob_yes: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:  # 置信度分箱的 ECE
    confidence = torch.maximum(prob_yes, 1.0 - prob_yes)  # 二分类置信度 = max(p, 1-p)
    prediction = (prob_yes >= 0.5).long()  # 预测类别
    correct = (prediction == labels).float()  # 每条预测是否正确
    boundaries = torch.linspace(0.0, 1.0, n_bins + 1)  # 10 个等宽箱的边界
    ece = 0.0  # 累加 ECE
    for bin_idx in range(n_bins):  # 遍历每个箱
        left = boundaries[bin_idx]  # 箱左边界
        right = boundaries[bin_idx + 1]  # 箱右边界
        if bin_idx == n_bins - 1:  # 最后一箱包含右端点
            in_bin = (confidence >= left) & (confidence <= right)  # 条件
        else:  # 其他箱左闭右开
            in_bin = (confidence >= left) & (confidence < right)  # 条件
        count = int(in_bin.sum())  # 箱内样本数
        if count == 0:  # 空箱跳过
            continue  # 进入下一箱
        avg_conf = float(confidence[in_bin].mean())  # 箱内平均置信度
        avg_acc = float(correct[in_bin].mean())  # 箱内平均准确率
        ece += (count / confidence.numel()) * abs(avg_acc - avg_conf)  # 按样本占比加权
    return ece  # 返回 ECE


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, min_temp: float = 0.2, max_temp: float = 5.0, steps: int = 97) -> float:  # 在验证/校准集上网格搜索温度 T
    best_temp = 1.0  # 初始温度
    best_nll = float("inf")  # 初始负对数似然
    for temp in torch.linspace(min_temp, max_temp, steps):  # 遍历候选温度
        nll = float(F.cross_entropy(logits / temp, labels))  # T 越大分布越平滑
        if nll < best_nll:  # 找到更小的 NLL
            best_nll = nll  # 更新最优 NLL
            best_temp = float(temp)  # 更新最优温度
    return best_temp  # 返回校准后的温度


def selective_metrics(prob_yes: torch.Tensor, labels: torch.Tensor, threshold: float) -> dict[str, float]:  # 基于置信度门限的选择性回答/拒答指标
    confidence = torch.maximum(prob_yes, 1.0 - prob_yes)  # 二分类置信度
    abstain = confidence < threshold  # 低于门限就拒答
    answered = ~abstain  # 其余样本正常回答
    prediction = (prob_yes >= 0.5).long()  # 正常回答时的预测
    refusal_rate = float(abstain.float().mean())  # 拒答比例
    coverage = float(answered.float().mean())  # 回答覆盖率 = 1 - 拒答率
    if int(answered.sum()) == 0:  # 全部拒答的退化情况
        selective_accuracy = 0.0  # 没有回答时无法定义准确率
    else:  # 至少回答了一部分
        selective_accuracy = float((prediction[answered] == labels[answered]).float().mean())  # 已回答样本上的准确率
    return {  # 返回指标
        "threshold": threshold,  # 使用的门限
        "refusal_rate": refusal_rate,  # 拒答率
        "coverage": coverage,  # 覆盖率
        "selective_accuracy": selective_accuracy,  # 选择性准确率
    }  # 结束字典
