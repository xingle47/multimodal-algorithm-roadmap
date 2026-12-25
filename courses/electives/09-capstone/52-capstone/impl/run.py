"""Capstone toy pipeline: synthetic data, training, evaluation, and artifacts.

Run from the repository root with:

    .venv/Scripts/python courses/electives/09-capstone/52-capstone/impl/run.py

The task is synthetic and deliberately small.  It tests the complete project
loop, not the accuracy of a real vision-language model.
"""

from __future__ import annotations  # 允许类型注解延迟求值，兼容较老的 Python
import argparse  # 解析命令行参数，方便复现不同 seed/epochs
import hashlib  # 计算数据集指纹，给复现实验留证据
import json  # 写出配置、指标和预测文件
import platform  # 记录 Python 环境信息
import time  # 测量训练与推理耗时
from pathlib import Path  # 跨平台拼接课程目录与产物路径
import numpy as np  # 生成合成图像并做 bootstrap 置信区间
import torch  # 导入 PyTorch 主包
from torch.nn import functional as F  # 使用交叉熵损失
from torch.utils.data import DataLoader, TensorDataset  # 构造小批量训练数据
from core import TinyVLM, TextOnlyBaseline, VisionOnlyBaseline  # 导入本课三个模型

COLORS = ("red", "green", "blue", "yellow")  # 合成场景中的四种物体颜色
SHAPES = ("circle", "square", "triangle", "diamond")  # 四类待预测形状
ASK_TOKEN = 0  # 文本查询中的固定任务 token
COLOR_OFFSET = 1  # 颜色 token 从 1 开始编号
VOCAB_SIZE = 1 + len(COLORS)  # 固定任务 token 加四种颜色
COLOR_RGB = np.array(  # 四种颜色对应的 RGB 填充值
    [  # 开始颜色表
        [1.0, 0.0, 0.0],  # 红色
        [0.0, 1.0, 0.0],  # 绿色
        [0.0, 0.0, 1.0],  # 蓝色
        [1.0, 1.0, 0.0],  # 黄色（红+绿）
    ],  # 结束颜色表
    dtype=np.float32,  # 与图像张量保持 float32
)  # 结束 COLOR_RGB
DATA_CONFIG = {  # 数据划分与图像尺寸
    "train_size": 1536,  # 训练集样本数
    "val_size": 256,  # 验证集样本数
    "test_size": 512,  # 测试集样本数
    "image_size": 16,  # 图像边长：2x2 个 8x8 物体格子
    "cell_size": 8,  # 每个物体格子的边长
    "noise_std": 0.015,  # 背景像素噪声强度
}  # 结束数据配置
MODEL_CONFIG = {  # 主模型与基线的共享结构配置
    "d_model": 64,  # 视觉/文本/融合表示维度
    "hidden": 128,  # 视觉 token MLP 的隐藏层宽度
    "n_heads": 4,  # 交叉注意力头数
    "cell_size": 8,  # 每个格子的边长，必须与数据配置一致
}  # 结束模型配置
TRAIN_CONFIG = {  # 训练超参数
    "epochs": 20,  # 训练轮数
    "batch_size": 64,  # 每批样本数
    "learning_rate": 3e-3,  # AdamW 学习率
    "weight_decay": 1e-4,  # 轻微权重衰减
}  # 结束训练配置
SHAPE_MASKS = None  # 延迟到函数定义后缓存四个形状的布尔掩码


def parse_args() -> argparse.Namespace:  # 定义命令行接口
    parser = argparse.ArgumentParser(description="52-capstone synthetic VLM pipeline")  # 创建解析器
    parser.add_argument("--seed", type=int, default=42)  # 固定随机种子
    parser.add_argument("--epochs", type=int, default=TRAIN_CONFIG["epochs"])  # 覆盖训练轮数
    parser.add_argument("--device", type=str, default="cpu")  # 默认在 CPU 上给出可复现耗时
    parser.add_argument("--output-dir", type=str, default="")  # 自定义产物目录
    return parser.parse_args()  # 返回解析结果


def shape_mask(shape_id: int, size: int) -> np.ndarray:  # 生成一个形状在 size x size 格子里 0/1 掩码
    rows, cols = np.mgrid[0:size, 0:size]  # 每个像素的 (行, 列) 坐标网格
    center = (size - 1) / 2.0  # 8x8 格子的中心坐标是 3.5
    if shape_id == 0:  # 圆形
        distance = (rows - center) ** 2 + (cols - center) ** 2  # 到中心的平方欧氏距离
        mask = distance <= (size * 0.37) ** 2  # 半径约为边长的 0.37
    elif shape_id == 1:  # 方形
        mask = (rows >= 1) & (rows <= size - 2)  # 上下各留 1 像素边距
        mask = mask & (cols >= 1) & (cols <= size - 2)  # 左右各留 1 像素边距
    elif shape_id == 2:  # 三角形：从顶部向底部逐渐变宽
        mask = (rows >= 1) & (np.abs(cols - center) <= rows * 0.5)  # 每行宽度随行号线性增加
    elif shape_id == 3:  # 菱形
        mask = np.abs(rows - center) + np.abs(cols - center) <= size * 0.40  # 曼哈顿距离阈值
    else:  # 形状编号越界
        raise ValueError(f"unknown shape_id: {shape_id}")  # 显式报错，避免静默生成错误数据
    return mask.astype(np.float32)  # 统一成 float32 掩码


def init_shape_masks() -> list[np.ndarray]:  # 预计算四个 8x8 形状掩码，避免每个样本重复算
    return [shape_mask(shape_id, 8) for shape_id in range(len(SHAPES))]  # 按形状编号依次生成


def render_scene(shapes_for_color: np.ndarray, cells_for_color: np.ndarray, rng: np.random.Generator) -> np.ndarray:  # 把一个场景画成 RGB 图像
    image = np.zeros((3, DATA_CONFIG["image_size"], DATA_CONFIG["image_size"]), dtype=np.float32)  # 黑底图像
    for color_id in range(len(COLORS)):  # 按颜色逐个画物体
        shape_id = int(shapes_for_color[color_id])  # 该颜色对应的形状编号
        cell_id = int(cells_for_color[color_id])  # 该颜色在 2x2 场景格子里的位置
        row0 = (cell_id // 2) * DATA_CONFIG["cell_size"]  # 格子的起始行
        col0 = (cell_id % 2) * DATA_CONFIG["cell_size"]  # 格子的起始列
        mask = SHAPE_MASKS[shape_id].astype(bool)  # 取缓存的形状掩码并转成布尔索引
        patch = image[:, row0 : row0 + DATA_CONFIG["cell_size"], col0 : col0 + DATA_CONFIG["cell_size"]]  # 当前格子的视图
        patch[:, mask] = COLOR_RGB[color_id][:, None]  # 用颜色 RGB 填充形状所在像素
    noise = rng.normal(0.0, DATA_CONFIG["noise_std"], image.shape).astype(np.float32)  # 加一点像素噪声
    image = np.clip(image + noise, 0.0, 1.0)  # 把像素裁到 [0, 1]
    return image  # 返回 (3, 16, 16) 的合成图像


def generate_split(num_samples: int, seed: int) -> dict[str, torch.Tensor]:  # 生成一个固定大小的合成多模态数据集
    rng = np.random.default_rng(seed)  # 用独立 NumPy 随机状态生成数据
    images = np.zeros((num_samples, 3, DATA_CONFIG["image_size"], DATA_CONFIG["image_size"]), dtype=np.float32)  # 图像张量缓存
    tokens = np.zeros((num_samples, 2), dtype=np.int64)  # 每条样本两个查询 token
    labels = np.zeros((num_samples,), dtype=np.int64)  # 每条样本一个形状标签
    for index in range(num_samples):  # 逐条生成样本
        shapes_for_color = rng.permutation(len(SHAPES))  # 四种形状随机分配给四种颜色
        cells_for_color = rng.permutation(4)  # 四种颜色随机放到四个场景格子
        query_color = int(rng.integers(0, len(COLORS)))  # 查询随机指定一种颜色
        target_shape = int(shapes_for_color[query_color])  # 标签是查询颜色对应物体的形状
        images[index] = render_scene(shapes_for_color, cells_for_color, rng)  # 生成该样本图像
        tokens[index, 0] = ASK_TOKEN  # 第一个 token 表示“问形状”
        tokens[index, 1] = query_color + COLOR_OFFSET  # 第二个 token 表示颜色
        labels[index] = target_shape  # 记录形状标签
    return {  # 返回 PyTorch 可直接使用的数据集字典
        "images": torch.from_numpy(images),  # (N, 3, 16, 16)
        "tokens": torch.from_numpy(tokens),  # (N, 2)
        "labels": torch.from_numpy(labels),  # (N,)
    }  # 结束数据集字典


def dataset_fingerprint(data: dict[str, torch.Tensor]) -> str:  # 对数据集内容计算 SHA-256 指纹
    hasher = hashlib.sha256()  # 创建哈希对象
    for key in ("images", "tokens", "labels"):  # 按固定顺序加入三个张量
        array = data[key].detach().cpu().numpy()  # 转到 CPU 并变成 NumPy 数组
        hasher.update(np.ascontiguousarray(array).tobytes())  # 加入连续内存的原始字节
    return hasher.hexdigest()  # 返回可写进配置的十六进制摘要


def label_counts(labels: torch.Tensor) -> list[int]:  # 统计每个形状类别的样本数
    return [int((labels == class_id).sum().item()) for class_id in range(len(SHAPES))]  # 返回四个类别的计数


def count_parameters(model: torch.nn.Module) -> int:  # 统计可训练参数量
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)  # 累加所有可训练元素


@torch.no_grad()  # 评估时不记录梯度，节省内存并加快速度
def predict_logits(model: torch.nn.Module, data: dict[str, torch.Tensor], device: torch.device, batch_size: int = 256) -> torch.Tensor:  # 分块前向并返回所有样本的 logits
    model.eval()  # 切到评估模式，关闭 dropout
    parts = []  # 收集各 batch 的 logits
    total = data["labels"].shape[0]  # 数据集样本总数
    for start in range(0, total, batch_size):  # 按 batch_size 遍历
        end = min(start + batch_size, total)  # 当前分块的结束位置
        images = data["images"][start:end].to(device)  # 当前分块图像
        tokens = data["tokens"][start:end].to(device)  # 当前分块查询
        logits = model(images, tokens)  # (B, num_classes)
        parts.append(logits.cpu())  # 存回 CPU，避免占用显存
    return torch.cat(parts, dim=0)  # (N, num_classes)


def macro_f1_score(predictions: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:  # 手写宏平均 F1
    scores = []  # 收集每个类别的 F1
    for class_id in range(num_classes):  # 逐类计算
        true_positive = int(((predictions == class_id) & (labels == class_id)).sum().item())  # TP
        false_positive = int(((predictions == class_id) & (labels != class_id)).sum().item())  # FP
        false_negative = int(((predictions != class_id) & (labels == class_id)).sum().item())  # FN
        denominator = 2 * true_positive + false_positive + false_negative  # F1 的分母
        score = 0.0 if denominator == 0 else 2.0 * true_positive / denominator  # 空类时约定为 0
        scores.append(score)  # 记录该类 F1
    return float(sum(scores) / len(scores))  # 宏平均：各类 F1 的算术平均


def bootstrap_accuracy_ci(predictions: torch.Tensor, labels: torch.Tensor, seed: int, repeats: int = 2000) -> list[float]:  # 用 bootstrap 估计准确率的 95% 置信区间
    correct = (predictions.cpu().numpy() == labels.cpu().numpy()).astype(np.float64)  # 每条样本对错
    rng = np.random.default_rng(seed)  # 固定 bootstrap 的随机性
    indices = rng.integers(0, len(correct), size=(repeats, len(correct)))  # 有放回抽样的下标
    samples = correct[indices].mean(axis=1)  # 每次重采样的准确率
    lower, upper = np.quantile(samples, [0.025, 0.975])  # 取 2.5% 和 97.5% 分位数
    return [float(lower), float(upper)]  # 返回置信区间上下界


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, seed: int = 0) -> dict[str, object]:  # 由 logits 计算一套完整评估指标
    predictions = logits.argmax(dim=-1)  # 取概率最大的类别
    num_classes = logits.shape[1]  # 类别数
    accuracy = float((predictions == labels).float().mean().item())  # 准确率
    loss = float(F.cross_entropy(logits, labels).item())  # 交叉熵损失
    per_class_accuracy = {}  # 每类召回率
    for class_id in range(num_classes):  # 逐类计算
        mask = labels == class_id  # 该类别的样本掩码
        per_class_accuracy[SHAPES[class_id]] = float((predictions[mask] == class_id).float().mean().item())  # 该类中预测正确的比例
    return {  # 返回可 JSON 化的指标字典
        "loss": loss,  # 平均交叉熵
        "accuracy": accuracy,  # 总体准确率
        "macro_f1": macro_f1_score(predictions, labels, num_classes),  # 宏平均 F1
        "accuracy_ci95": bootstrap_accuracy_ci(predictions, labels, seed=seed),  # 准确率的 95% bootstrap 区间
        "per_class_accuracy": per_class_accuracy,  # 每类召回率
        "num_samples": int(labels.shape[0]),  # 样本数
    }  # 结束指标字典


def fit_model(model: torch.nn.Module, train_data: dict[str, torch.Tensor], val_data: dict[str, torch.Tensor], train_config: dict[str, object], seed: int, device: torch.device, verbose: bool = False) -> dict[str, object]:  # 训练模型并按验证集挑最佳轮次
    started = time.perf_counter()  # 记录训练开始时间
    dataset = TensorDataset(train_data["images"], train_data["tokens"], train_data["labels"])  # 用三张量构造 Dataset
    generator = torch.Generator().manual_seed(seed)  # 固定 DataLoader 的打乱顺序
    loader = DataLoader(dataset, batch_size=int(train_config["batch_size"]), shuffle=True, generator=generator)  # 小批量迭代器
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train_config["learning_rate"]), weight_decay=float(train_config["weight_decay"]))  # 优化器
    best_state = None  # 保存验证集最佳参数
    best_accuracy = -1.0  # 最佳验证准确率
    best_loss = float("inf")  # 最佳验证损失，用于同准确率时打破平局
    best_epoch = 0  # 最佳轮次
    history = []  # 记录每轮训练/验证指标
    for epoch in range(1, int(train_config["epochs"]) + 1):  # 逐轮训练
        model.train()  # 切到训练模式
        running_loss = 0.0  # 本轮累计损失
        running_count = 0  # 本轮累计样本数
        for images, tokens, labels in loader:  # 遍历训练 batch
            images = images.to(device)  # 图像搬到目标设备
            tokens = tokens.to(device)  # 查询搬到目标设备
            labels = labels.to(device)  # 标签搬到目标设备
            optimizer.zero_grad(set_to_none=True)  # 清空上一步梯度
            logits = model(images, tokens)  # 前向得到形状 logits
            loss = F.cross_entropy(logits, labels)  # 交叉熵损失
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
            running_loss += float(loss.item()) * labels.shape[0]  # 累加按样本加权的损失
            running_count += labels.shape[0]  # 累加样本数
        train_loss = running_loss / running_count  # 本轮平均训练损失
        val_logits = predict_logits(model, val_data, device)  # 验证集前向
        val_metrics = compute_metrics(val_logits, val_data["labels"], seed=seed)  # 验证指标
        history.append({  # 记录当前轮的结果
            "epoch": epoch,  # 轮次
            "train_loss": train_loss,  # 训练损失
            "val_loss": val_metrics["loss"],  # 验证损失
            "val_accuracy": val_metrics["accuracy"],  # 验证准确率
        })  # 结束本轮记录
        if verbose:  # 主模型训练时打印进度
            print(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}")  # 输出每轮关键指标
        improved = val_metrics["accuracy"] > best_accuracy  # 准确率是否提高
        tie_break = val_metrics["accuracy"] == best_accuracy and val_metrics["loss"] < best_loss  # 准确率相同但损失更低
        if improved or tie_break:  # 需要更新最佳模型
            best_accuracy = float(val_metrics["accuracy"])  # 保存最佳验证准确率
            best_loss = float(val_metrics["loss"])  # 保存最佳验证损失
            best_epoch = epoch  # 保存最佳轮次
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}  # 拷贝一份 CPU 参数
    model.load_state_dict(best_state)  # 恢复验证集最佳参数
    return {  # 返回训练摘要
        "best_epoch": best_epoch,  # 最佳轮次
        "best_val_accuracy": best_accuracy,  # 最佳验证准确率
        "best_val_loss": best_loss,  # 最佳验证损失
        "seconds": time.perf_counter() - started,  # 训练耗时
        "history": history,  # 完整训练曲线
    }  # 结束训练摘要


def stratified_indices(labels: torch.Tensor, fraction: float, seed: int) -> torch.Tensor:  # 按类别分层抽取训练子集
    rng = np.random.default_rng(seed)  # 固定子集采样随机性
    array = labels.cpu().numpy()  # 标签转到 NumPy
    selected = []  # 收集每类选中的下标
    for class_id in range(len(SHAPES)):  # 逐类抽样，保证数据规模曲线类别均衡
        class_indices = np.flatnonzero(array == class_id)  # 该类别的全部训练下标
        rng.shuffle(class_indices)  # 打乱顺序
        take = max(1, int(round(len(class_indices) * fraction)))  # 至少保留一个样本
        selected.append(class_indices[:take])  # 取前 take 个
    combined = np.concatenate(selected)  # 拼接各类下标
    rng.shuffle(combined)  # 再整体打乱
    return torch.from_numpy(combined).long()  # 转成 LongTensor


def subset_dataset(data: dict[str, torch.Tensor], fraction: float, seed: int) -> dict[str, torch.Tensor]:  # 构造分层训练子集
    indices = stratified_indices(data["labels"], fraction, seed)  # 得到选中下标
    return {key: tensor[indices] for key, tensor in data.items()}  # 保持字段结构不变


def measure_latency(model: torch.nn.Module, data: dict[str, torch.Tensor], device: torch.device, repeats: int = 200) -> float:  # 测量单样本 CPU/GPU 推理延迟
    model.eval()  # 评估模式
    images = data["images"][:1].to(device)  # 取一条图像
    tokens = data["tokens"][:1].to(device)  # 取一条查询
    with torch.no_grad():  # 关闭梯度
        for _ in range(20):  # 预热，排除首次初始化开销
            model(images, tokens)  # 单次前向
        if device.type == "cuda":  # GPU 异步执行时先同步
            torch.cuda.synchronize()  # 等待预热完成
        started = time.perf_counter()  # 开始计时
        for _ in range(repeats):  # 重复推理
            model(images, tokens)  # 单次前向
        if device.type == "cuda":  # 计时结束前同步 GPU
            torch.cuda.synchronize()  # 确保所有核函数完成
        elapsed = time.perf_counter() - started  # 总耗时
    return elapsed / repeats * 1000.0  # 换算成毫秒/样本


def write_predictions(path: Path, logits: torch.Tensor, data: dict[str, torch.Tensor]) -> None:  # 写出测试集逐样本预测
    probabilities = torch.softmax(logits, dim=-1)  # 转成概率
    confidence, predictions = probabilities.max(dim=-1)  # 最大概率及其类别
    with path.open("w", encoding="utf-8") as handle:  # 打开 JSONL 文件
        for index in range(data["labels"].shape[0]):  # 遍历测试样本
            color_id = int(data["tokens"][index, 1].item()) - COLOR_OFFSET  # 从 token 还原查询颜色
            record = {  # 一条可审计的预测记录
                "id": index,  # 样本编号
                "query_color": COLORS[color_id],  # 查询颜色
                "query_text": f"what shape is the {COLORS[color_id]} object?",  # 对应的自然语言查询
                "target_shape": SHAPES[int(data["labels"][index].item())],  # 真值形状
                "predicted_shape": SHAPES[int(predictions[index].item())],  # 预测形状
                "confidence": round(float(confidence[index].item()), 4),  # 预测置信度
                "correct": bool(predictions[index].item() == data["labels"][index].item()),  # 是否预测正确
            }  # 结束记录
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")  # 写一行 JSON


def write_json(path: Path, payload: dict[str, object]) -> None:  # 以 UTF-8 缩进格式写 JSON
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # 序列化并写文件


def build_report(summary: dict[str, object]) -> str:  # 用实际指标生成一页项目报告
    baseline_rows = []  # 收集基线表格行
    for name, metrics in summary["baselines"].items():  # 遍历两个基线
        baseline_rows.append(f"| {name} | {metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} | {metrics['accuracy_ci95'][0]:.4f}-{metrics['accuracy_ci95'][1]:.4f} |")  # 添加一行
    scale_rows = []  # 收集数据规模表格行
    for row in summary["data_scale"]:  # 遍历数据规模实验
        metrics = row["metrics"]  # 取出该规模指标
        scale_rows.append(f"| {row['fraction']:.2f} | {row['train_size']} | {metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} |")  # 添加一行
    report_lines = [  # 逐行构造报告，保证每个代码行都有注释
        "# Capstone 端到端机制实验报告",  # 报告标题
        "",  # 空行
        "> 本报告由 `impl/run.py` 在真实运行后自动生成；所有数字都来自本次运行，不是论文结果。",  # 报告来源说明
        "",  # 空行
        "## 1. 项目定义",  # 第一节标题
        "",  # 空行
        f"- 任务：给定一张包含 4 个彩色形状的合成场景，以及“what shape is the {COLORS[0]} object?”这类查询，预测被查询颜色对应物体的形状。",  # 任务定义
        "- 数据：2x2 个 8x8 物体格子拼成 16x16 RGB 图像；4 种颜色、4 种形状，每个场景内部颜色与形状采用随机一一对应。",  # 数据定义
        f"- 输出：4 类形状分类；训练/验证/测试集分别为 {summary['data']['train_size']} / {summary['data']['val_size']} / {summary['data']['test_size']} 条。",  # 数据规模
        "- 主模型：视觉格子 token 化 + 文本查询编码 + 多头交叉注意力适配器 + 线性分类头。",  # 模型定义
        "",  # 空行
        "## 2. 核心结果",  # 第二节标题
        "",  # 空行
        "| 模型 | 测试准确率 | 宏平均 F1 | 95% bootstrap 区间 |",  # 结果表头
        "|---|---:|---:|---:|",  # 表格对齐
        f"| 主模型（VLM 适配器） | {summary['main']['accuracy']:.4f} | {summary['main']['macro_f1']:.4f} | {summary['main']['accuracy_ci95'][0]:.4f}-{summary['main']['accuracy_ci95'][1]:.4f} |",  # 主模型结果
        chr(10).join(baseline_rows),  # 两个基线的结果行
        "",  # 空行
        f"主模型约有 {summary['parameters']['main']:,} 个可训练参数；单样本延迟约 {summary['latency_ms_per_sample']:.3f} ms（{summary['device']}，batch=1，测量 {summary['latency_repeats']} 次）。训练与评估总耗时约 {summary['runtime_seconds']:.2f} 秒。",  # 参数量与耗时
        "",  # 空行
        "## 3. 数据规模消融",  # 第三节标题
        "",  # 空行
        "| 训练集比例 | 训练样本数 | 准确率 | 宏平均 F1 |",  # 数据规模表头
        "|---:|---:|---:|---:|",  # 表格对齐
        chr(10).join(scale_rows),  # 数据规模结果行
        "",  # 空行
        "> 该合成任务在 10% 训练数据时已达到测试集上限，因此数据规模曲线只用于展示消融流程，不能用来推断真实 VLM 的数据效率。",  # 饱和说明
        "",  # 空行
        "## 4. 输入依赖检查",  # 第四节标题
        "",  # 空行
        f"- 打乱查询 token：准确率 {summary['input_swap']['shuffled_query']['accuracy']:.4f}。",  # 打乱查询结果
        f"- 打乱图像：准确率 {summary['input_swap']['shuffled_image']['accuracy']:.4f}。",  # 打乱图像结果
        "",  # 空行
        "如果打乱任一输入后准确率接近随机水平（4 类任务为 0.25），说明主模型确实在使用文本查询和视觉内容，而不是只记住了训练分布。",  # 输入依赖说明
        "",  # 空行
        "## 5. 局限",  # 第五节标题
        "",  # 空行
        "- 合成场景只有 4 个物体、4 种颜色和 4 种形状，不能代表真实图像的遮挡、分辨率变化和开放词汇。",  # 局限一
        "- 这不是 VILA 的复现：没有 CLIP ViT、Llama-2、真实预训练语料、文本生成或 instruction tuning。",  # 局限二
        "- 测试集来自同一合成分布；结果只说明流程闭环和输入交互是否成立，不是绝对性能或论文结论。",  # 局限三
        "- 4 类准确率的 bootstrap 区间只反映有限测试集采样不确定性，不覆盖训练随机性之外的数据分布变化。",  # 局限四
        "",  # 空行
        "## 6. 复现",  # 第六节标题
        "",  # 空行
        f"- seed：{summary['seed']}；设备：{summary['device']}；PyTorch：{summary['environment']['torch']}。",  # 种子与设备
        "- 运行命令：`.venv/Scripts/python courses/electives/09-capstone/52-capstone/impl/run.py`。",  # 运行命令
        "- 配置文件：`config.json`；指标文件：`metrics.json`；逐样本预测：`predictions.jsonl`。",  # 产物文件
        f"- 数据指纹：train `{summary['data']['fingerprints']['train'][:16]}...`、val `{summary['data']['fingerprints']['val'][:16]}...`、test `{summary['data']['fingerprints']['test'][:16]}...`。",  # 数据指纹
    ]  # 结束报告行列表
    return "\n".join(report_lines)  # 用换行拼接完整报告


def main() -> None:  # 程序入口
    global SHAPE_MASKS  # 允许初始化全局形状缓存
    args = parse_args()  # 读取命令行参数
    SHAPE_MASKS = init_shape_masks()  # 预计算四个形状掩码
    np.random.seed(args.seed)  # 固定 NumPy 全局种子
    torch.manual_seed(args.seed)  # 固定 PyTorch CPU 种子
    torch.set_num_threads(1)  # 单线程便于得到稳定的 CPU 耗时
    device = torch.device(args.device)  # 选择 CPU 或 CUDA
    if device.type == "cuda" and not torch.cuda.is_available():  # 请求 GPU 但机器没有 GPU
        raise RuntimeError("CUDA requested but not available")  # 明确报错
    if device.type == "cuda":  # 有 GPU 时同步设置种子
        torch.cuda.manual_seed_all(args.seed)  # 给所有 GPU 设置种子
    overall_started = time.perf_counter()  # 记录流水线总开始时间
    train_data = generate_split(DATA_CONFIG["train_size"], args.seed + 1)  # 训练集
    val_data = generate_split(DATA_CONFIG["val_size"], args.seed + 2)  # 验证集
    test_data = generate_split(DATA_CONFIG["test_size"], args.seed + 3)  # 测试集，只在最终评估用
    fingerprints = {  # 三个划分的内容指纹
        "train": dataset_fingerprint(train_data),  # 训练数据指纹
        "val": dataset_fingerprint(val_data),  # 验证数据指纹
        "test": dataset_fingerprint(test_data),  # 测试数据指纹
    }  # 结束指纹字典
    print(f"device={device} seed={args.seed} torch={torch.__version__}")  # 打印环境
    print(f"train={len(train_data['labels'])} val={len(val_data['labels'])} test={len(test_data['labels'])}")  # 打印数据规模
    print(f"image_shape={tuple(train_data['images'].shape)} text_shape={tuple(train_data['tokens'].shape)} vocab={VOCAB_SIZE}")  # 打印张量形状
    print(f"train_label_counts={label_counts(train_data['labels'])}")  # 打印类别分布
    model = TinyVLM(VOCAB_SIZE, len(SHAPES), **MODEL_CONFIG).to(device)  # 构造主模型并搬到设备
    main_parameters = count_parameters(model)  # 统计主模型参数
    print(f"[main] params={main_parameters:,}")  # 打印参数量
    main_fit = fit_model(model, train_data, val_data, {**TRAIN_CONFIG, "epochs": args.epochs}, args.seed, device, verbose=True)  # 训练主模型
    main_logits = predict_logits(model, test_data, device)  # 测试集前向
    main_metrics = compute_metrics(main_logits, test_data["labels"], seed=args.seed)  # 测试集指标
    print(f"[main] best_epoch={main_fit['best_epoch']} test_acc={main_metrics['accuracy']:.4f} macro_f1={main_metrics['macro_f1']:.4f} ci95={main_metrics['accuracy_ci95']}")  # 打印主模型结果
    baselines = {}  # 收集基线结果
    baseline_fits = {}  # 收集基线训练摘要
    baseline_models = {  # 两个只看单一模态的基线
        "text_only": TextOnlyBaseline(VOCAB_SIZE, len(SHAPES), d_model=MODEL_CONFIG["d_model"]),  # 文本查询基线
        "vision_only": VisionOnlyBaseline(len(SHAPES), d_model=MODEL_CONFIG["d_model"], hidden=MODEL_CONFIG["hidden"], cell_size=MODEL_CONFIG["cell_size"]),  # 图像基线
    }  # 结束基线字典
    for name, baseline_model in baseline_models.items():  # 逐一训练基线
        baseline_model = baseline_model.to(device)  # 搬到目标设备
        fit_info = fit_model(baseline_model, train_data, val_data, {**TRAIN_CONFIG, "epochs": args.epochs}, args.seed, device)  # 训练基线
        metrics = compute_metrics(predict_logits(baseline_model, test_data, device), test_data["labels"], seed=args.seed)  # 测试基线
        baselines[name] = metrics  # 保存指标
        baseline_fits[name] = fit_info  # 保存基线最佳轮次和耗时
        print(f"[{name}] params={count_parameters(baseline_model):,} test_acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} best_epoch={fit_info['best_epoch']}")  # 打印基线结果
    scale_results = []  # 收集数据规模消融结果
    for fraction in (0.05, 0.10, 0.25):  # 5%、10% 和 25% 三个训练数据规模
        subset = subset_dataset(train_data, fraction, args.seed + 11)  # 分层抽取训练子集
        scale_model = TinyVLM(VOCAB_SIZE, len(SHAPES), **MODEL_CONFIG).to(device)  # 独立初始化模型
        fit_info = fit_model(scale_model, subset, val_data, {**TRAIN_CONFIG, "epochs": args.epochs}, args.seed, device)  # 训练子集模型
        metrics = compute_metrics(predict_logits(scale_model, test_data, device), test_data["labels"], seed=args.seed)  # 同一测试集评估
        scale_results.append({"fraction": fraction, "train_size": int(subset["labels"].shape[0]), "metrics": metrics, "best_epoch": fit_info["best_epoch"]})  # 记录一行
        print(f"[scale {fraction:.2f}] train_n={len(subset['labels'])} test_acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}")  # 打印消融结果
    scale_results.append({"fraction": 1.0, "train_size": int(train_data["labels"].shape[0]), "metrics": main_metrics, "best_epoch": main_fit["best_epoch"]})  # 100% 行复用主模型结果
    swap_generator = torch.Generator().manual_seed(args.seed + 21)  # 固定查询打乱顺序
    shuffled_query = test_data["tokens"][torch.randperm(test_data["tokens"].shape[0], generator=swap_generator)]  # 在测试集内打乱查询
    query_swap_data = {**test_data, "tokens": shuffled_query}  # 替换查询，图像和标签不动
    query_swap_metrics = compute_metrics(predict_logits(model, query_swap_data, device), test_data["labels"], seed=args.seed)  # 打乱查询后的准确率
    image_generator = torch.Generator().manual_seed(args.seed + 22)  # 固定图像打乱顺序
    shuffled_images = test_data["images"][torch.randperm(test_data["images"].shape[0], generator=image_generator)]  # 在测试集内打乱图像
    image_swap_data = {**test_data, "images": shuffled_images}  # 替换图像，查询和标签不动
    image_swap_metrics = compute_metrics(predict_logits(model, image_swap_data, device), test_data["labels"], seed=args.seed)  # 打乱图像后的准确率
    print(f"[swap] query_acc={query_swap_metrics['accuracy']:.4f} image_acc={image_swap_metrics['accuracy']:.4f}")  # 打印输入依赖检查
    latency = measure_latency(model, test_data, device)  # 测量单样本延迟
    output_dir = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent / "artifacts"  # 选择产物目录
    output_dir.mkdir(parents=True, exist_ok=True)  # 确保产物目录存在
    runtime_seconds = time.perf_counter() - overall_started  # 总耗时
    environment = {  # 记录运行环境
        "python": platform.python_version(),  # Python 版本
        "platform": platform.platform(),  # 操作系统
        "torch": torch.__version__,  # PyTorch 版本
        "numpy": np.__version__,  # NumPy 版本
        "device": str(device),  # 实际设备
        "threads": torch.get_num_threads(),  # CPU 线程数
    }  # 结束环境字典
    data_summary = {  # 写进配置与报告的数据摘要
        "train_size": int(train_data["labels"].shape[0]),  # 训练集大小
        "val_size": int(val_data["labels"].shape[0]),  # 验证集大小
        "test_size": int(test_data["labels"].shape[0]),  # 测试集大小
        "image_shape": list(train_data["images"].shape[1:]),  # 单张图像形状
        "text_shape": list(train_data["tokens"].shape[1:]),  # 单条查询形状
        "vocab_size": VOCAB_SIZE,  # 查询词表大小
        "num_classes": len(SHAPES),  # 形状类别数
        "color_names": list(COLORS),  # 颜色列表
        "shape_names": list(SHAPES),  # 形状列表
        "train_label_counts": label_counts(train_data["labels"]),  # 训练集类别分布
        "test_label_counts": label_counts(test_data["labels"]),  # 测试集类别分布
        "fingerprints": fingerprints,  # 数据指纹
    }  # 结束数据摘要
    config = {  # 保存所有会影响复现的配置
        "course": "52-capstone",  # 课程标识
        "seed": args.seed,  # 随机种子
        "device": str(device),  # 设备
        "environment": environment,  # 环境版本
        "data": {**DATA_CONFIG, **data_summary},  # 数据配置与摘要
        "model": {"name": "TinyVLM", "config": MODEL_CONFIG},  # 主模型结构
        "training": {**TRAIN_CONFIG, "epochs": args.epochs},  # 训练配置
        "baselines": ["text_only", "vision_only"],  # 基线名称
        "data_scale_fractions": [0.05, 0.10, 0.25, 1.0],  # 数据规模消融比例
        "artifacts": {"metrics": "metrics.json", "predictions": "predictions.jsonl", "report": "report.md"},  # 产物名
    }  # 结束配置
    summary = {  # 汇总所有指标，供 metrics JSON 与报告使用
        "seed": args.seed,  # 种子
        "device": str(device),  # 设备
        "environment": environment,  # 环境
        "parameters": {  # 各模型参数量
            "main": main_parameters,  # 主模型
            "text_only": count_parameters(baseline_models["text_only"]),  # 文本基线
            "vision_only": count_parameters(baseline_models["vision_only"]),  # 视觉基线
        },  # 结束参数字典
        "main": main_metrics,  # 主模型测试指标
        "baselines": baselines,  # 两个基线指标
        "data_scale": scale_results,  # 数据规模消融
        "input_swap": {"shuffled_query": query_swap_metrics, "shuffled_image": image_swap_metrics},  # 输入依赖检查
        "runtime_seconds": runtime_seconds,  # 全流程耗时
        "latency_ms_per_sample": latency,  # 单样本延迟
        "latency_repeats": 200,  # 延迟测量重复次数
        "training": {  # 训练摘要
            "main": main_fit,  # 主模型训练曲线
            "baselines": baseline_fits,  # 两个基线的训练摘要
        },  # 结束训练摘要
        "data": data_summary,  # 数据摘要
    }  # 结束汇总
    write_json(output_dir / "config.json", config)  # 保存配置
    write_json(output_dir / "metrics.json", summary)  # 保存指标与训练摘要
    write_predictions(output_dir / "predictions.jsonl", main_logits, test_data)  # 保存逐样本预测
    report = build_report(summary)  # 生成 Markdown 报告
    (output_dir / "report.md").write_text(report, encoding="utf-8")  # 保存报告
    print(f"latency_ms_per_sample={latency:.3f} runtime_seconds={runtime_seconds:.2f}")  # 打印耗时
    print(f"artifacts={output_dir}")  # 打印产物目录


if __name__ == "__main__":  # 只有直接执行脚本时运行
    main()  # 启动完整流程
