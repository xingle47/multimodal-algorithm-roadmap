"""Run the synthetic POPE-style object-hallucination experiment.

Run from the repository root with:
    .venv\\Scripts\\python.exe courses\\required\\05-data-eval-align-safety\\25-safety-reliability\\impl\\run.py
"""

from __future__ import annotations  # 延迟类型注解求值
import time  # 统计总运行时间
import torch  # 导入 PyTorch
from torch.nn import functional as F  # 导入 cross_entropy 等函数
from core import (  # 从同目录 core.py 导入实验组件
    OBJECT_NAMES,  # 物体名称与数量
    SCENE_PRIORS,  # 场景先验表
    TinyYesNoClassifier,  # 小型图像-文本 yes/no 分类器
    binary_metrics,  # 基础分类与幻觉指标
    build_features,  # 构造 (M,2K) 输入特征
    concat_query_sets,  # 拼接查询集合
    expected_calibration_error,  # 期望校准误差
    fit_temperature,  # 温度缩放拟合
    sample_evidence,  # 合成视觉证据
    sample_negative_queries,  # 采样负问题
    sample_positive_queries,  # 采样正问题
    sample_presence,  # 采样物体出现矩阵
    selective_metrics,  # 选择性回答/拒答指标
)  # 结束导入


def main() -> None:  # 主实验入口
    started = time.perf_counter()  # 记录开始时间
    seed = 2023  # 固定随机种子，保证可复现
    torch.manual_seed(seed)  # 设置全局随机种子
    generator = torch.Generator().manual_seed(seed)  # 独立的数据采样器
    device = torch.device("cpu")  # 本实验强制用 CPU，耗时短且结果稳定
    num_objects = len(OBJECT_NAMES)  # 物体类别数 K
    n_train_images = 1200  # 训练用合成图数量
    n_eval_images = 400  # 评估用合成图数量
    half = n_eval_images // 2  # 前一半用于校准，后一半用于测试

    train_presence = sample_presence(generator, n_train_images, SCENE_PRIORS)  # 训练图像的物体出现矩阵 (N,K)
    train_evidence = sample_evidence(train_presence, generator)  # 训练图像的视觉证据 (N,K)
    frequency = train_presence.float().mean(dim=0)  # 每个物体在训练集中的出现频率
    counts = train_presence.float().T @ train_presence.float()  # (K,K) 共现计数
    cooccurrence = counts / counts.diagonal().clamp(min=1.0).unsqueeze(1)  # (K,K) 条件共现 P(b|a)

    train_positive = sample_positive_queries(train_presence, 2, generator)  # 每图 2 个正问题
    train_negative = sample_negative_queries(train_presence, 2, "random", frequency, cooccurrence, generator)  # 每图 2 个随机负问题
    train_queries = concat_query_sets(train_positive, train_negative)  # 合并成训练集
    train_x = build_features(train_evidence, train_queries).to(device)  # (M,2K) 输入
    train_y = train_queries["label"].to(device)  # (M,) 标签

    eval_presence = sample_presence(generator, n_eval_images, SCENE_PRIORS)  # 评估图像的物体出现矩阵
    eval_evidence = sample_evidence(eval_presence, generator)  # 评估图像的视觉证据
    eval_positive = sample_positive_queries(eval_presence, 2, generator)  # 评估用的正问题
    negative_sets = {}  # 三种负采样策略的问题集合
    for strategy in ("random", "popular", "adversarial"):  # 逐个策略采样
        negative_sets[strategy] = sample_negative_queries(eval_presence, 2, strategy, frequency, cooccurrence, generator)  # 每图 2 个负问题
    query_sets = {name: concat_query_sets(eval_positive, neg) for name, neg in negative_sets.items()}  # 每种策略共享同一批正问题

    model = TinyYesNoClassifier(num_objects, hidden=64).to(device)  # 构建分类器
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)  # Adam 优化器
    param_count = sum(p.numel() for p in model.parameters())  # 统计参数量
    print(f"device={device} seed={seed}")  # 打印设备与种子
    print(f"objects={num_objects} images: train={n_train_images} eval={n_eval_images}")  # 打印数据规模
    print(f"train_queries={train_x.shape[0]} eval_queries_per_setting={query_sets['random']['image'].numel()} params={param_count}")  # 打印查询数与模型参数

    model.train()  # 切到训练模式
    for step in range(400):  # 全批量训练 400 步
        logits = model(train_x)  # 前向传播 (M,2)
        loss = F.cross_entropy(logits, train_y)  # 二分类交叉熵
        optimizer.zero_grad(set_to_none=True)  # 清空上一步梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 参数更新
        if step % 100 == 0 or step == 399:  # 周期性打印
            print(f"step={step:03d} loss={loss.item():.4f}")  # 打印当前 loss

    model.eval()  # 切到评估模式
    results = {}  # 保存每种策略的完整推理结果
    with torch.no_grad():  # 评估时不记录梯度
        for name, queries in query_sets.items():  # 遍历三种负采样策略
            features = build_features(eval_evidence, queries)  # (M,2K) 输入特征
            logits = model(features)  # (M,2) 的 logits
            results[name] = {"logits": logits, "labels": queries["label"], "images": queries["image"]}  # 保存结果

    print("--- POPE-style test split (second half of eval images) ---")  # 打印当前评估范围
    for name, result in results.items():  # 遍历三种策略
        mask = result["images"] >= half  # 只用后一半图像做测试
        test_logits = result["logits"][mask]  # 测试 logits
        test_labels = result["labels"][mask]  # 测试标签
        probabilities = torch.softmax(test_logits, dim=-1)[:, 1]  # 答 yes 的概率
        metrics = binary_metrics(probabilities, test_labels)  # 计算指标
        print(f"{name:>11s} n={test_labels.numel()} acc={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} f1={metrics['f1']:.4f} hallucination={metrics['hallucination_rate']:.4f} yes_rate={metrics['yes_rate']:.4f}")  # 打印该策略指标

    random_mask = results["random"]["images"] >= half  # 随机策略的测试掩码
    random_logits = results["random"]["logits"][random_mask]  # 随机策略测试 logits
    random_labels = results["random"]["labels"][random_mask]  # 随机策略测试标签
    calibration_mask = results["random"]["images"] < half  # 随机策略的校准掩码
    calibration_logits = results["random"]["logits"][calibration_mask]  # 校准 logits
    calibration_labels = results["random"]["labels"][calibration_mask]  # 校准标签
    temperature = fit_temperature(calibration_logits, calibration_labels)  # 在校准集上拟合温度 T
    raw_probs = torch.softmax(random_logits, dim=-1)[:, 1]  # 未缩放时的 yes 概率
    scaled_probs = torch.softmax(random_logits / temperature, dim=-1)[:, 1]  # 温度缩放后的 yes 概率
    ece_before = expected_calibration_error(raw_probs, random_labels)  # 缩放前 ECE
    ece_after = expected_calibration_error(scaled_probs, random_labels)  # 缩放后 ECE
    print(f"calibration: temperature={temperature:.3f} ece_before={ece_before:.4f} ece_after={ece_after:.4f}")  # 打印校准结果

    for threshold in (0.7, 0.8, 0.9):  # 三个置信度门限
        selection = selective_metrics(raw_probs, random_labels, threshold)  # 计算拒答指标
        print(f"refusal tau={threshold:.1f} refusal_rate={selection['refusal_rate']:.4f} coverage={selection['coverage']:.4f} selective_accuracy={selection['selective_accuracy']:.4f}")  # 打印选择性回答指标

    print("--- prompt perturbation: add bias to the yes logit (test split, random negatives) ---")  # 说明提示扰动实验
    for bias in (-1.0, 0.0, 1.0, 2.0):  # 从偏向“没有”到强烈偏向“有”
        shifted = torch.stack([random_logits[:, 0], random_logits[:, 1] + bias], dim=1)  # 仅给 yes logit 加偏置
        probabilities = torch.softmax(shifted, dim=-1)[:, 1]  # 扰动后的 yes 概率
        metrics = binary_metrics(probabilities, random_labels)  # 扰动后的分类/幻觉指标
        selection = selective_metrics(probabilities, random_labels, 0.8)  # 扰动后的拒答指标
        print(f"bias={bias:+.1f} acc={metrics['accuracy']:.4f} hallucination={metrics['hallucination_rate']:.4f} yes_rate={metrics['yes_rate']:.4f} refusal={selection['refusal_rate']:.4f} selective_acc={selection['selective_accuracy']:.4f}")  # 打印扰动结果

    elapsed = time.perf_counter() - started  # 计算总耗时
    print(f"elapsed_seconds={elapsed:.2f}")  # 打印总耗时


if __name__ == "__main__":  # 只有直接运行脚本时才执行
    main()  # 启动实验
