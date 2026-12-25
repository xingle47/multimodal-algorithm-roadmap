# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""合成多模态评测聚合器：分层指标、bootstrap、拒答/幻觉、circular eval 与 judge 敏感性。"""
from __future__ import annotations  # 延迟类型注解求值
import json  # JSONL 读写
import random  # 固定种子的抽样与数据合成
import re  # 从 judge 文本中抽取选项字母
import torch  # 张量版指标交叉校验（满足 code/ 的 PyTorch 参考源码约定）

CATEGORIES = ("chart", "ocr", "reasoning")  # 三个合成分桶
OPTIONS = ("A", "B", "C", "D")  # 四个选项


def write_jsonl(records: list[dict], path: str) -> None:  # 把记录写为 JSONL
    """每条记录占一行，保证可被 load_jsonl 读回。"""
    with open(path, "w", encoding="utf-8") as handle:  # 打开目标文件
        for record in records:  # 逐条记录
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")  # 一行一个 JSON


def load_jsonl(path: str) -> list[dict]:  # 读取 JSONL 预测文件
    """逐行解析 JSON，忽略空行。"""
    records = []  # 结果列表
    with open(path, "r", encoding="utf-8") as handle:  # 打开文件
        for line in handle:  # 逐行读取
            if line.strip():  # 跳过空行
                records.append(json.loads(line))  # 解析一行
    return records  # 返回记录列表


def format_pred_text(letter: str, style: int) -> str:  # 生成不同作答文本风格
    """模拟简洁字母、句子和带解释三种预测文本。"""
    if style == 0:  # 只输出字母
        return letter  # 严格 judge 可接受
    if style == 1:  # 在句子中给出字母
        return f"The answer is {letter}."  # 宽松 judge 可解析
    return f"I choose {letter} because the visual evidence supports it."  # 带解释的作答


def _correct_flags(n: int, n_correct: int, rng: random.Random) -> list[bool]:  # 生成固定正确数的旗标
    """返回 n 个布尔值，其中恰有 n_correct 个 True。"""
    flags = [True] * n_correct + [False] * (n - n_correct)  # 先构造再打乱
    rng.shuffle(flags)  # 打乱顺序
    return flags  # 返回


def _make_answerable_record(record_id: str, category: str, correct: bool, rng: random.Random, is_trap: bool) -> dict:  # 构造一条可回答记录
    """生成带标准答案、预测字母和预测文本的可回答样本。"""
    answer = rng.choice(OPTIONS)  # 随机标准答案
    if correct:  # 答对样本
        pred = answer  # 预测等于标准答案
    else:  # 答错样本
        others = [option for option in OPTIONS if option != answer]  # 其余三个选项
        pred = rng.choice(others)  # 选一个错误选项
    style = rng.randrange(3)  # 随机挑选预测文本风格
    return {  # 返回记录
        "id": record_id,  # 记录编号
        "category": category,  # 分桶
        "answer": answer,  # 标准答案字母
        "pred": pred,  # 解析后的预测字母
        "pred_text": format_pred_text(pred, style),  # 供 judge 解析的文本
        "answerable": True,  # 可回答
        "refused": False,  # 未拒答
        "is_trap": is_trap,  # 是否是陷阱样本
        "subset": "main",  # 属于主评测集
    }  # 结束记录


def make_synthetic_records(seed: int = 0) -> list[dict]:  # 生成合成评测集
    """生成 300 条基础样本、40 条不可回答样本和 20 条陷阱样本。"""
    rng = random.Random(seed)  # 固定随机源
    records = []  # 记录列表
    base_counts = (("chart", 90), ("ocr", 60), ("reasoning", 75))  # 每个分桶 100 条时的正确数
    for category, n_correct in base_counts:  # 逐分桶生成
        flags = _correct_flags(100, n_correct, rng)  # 固定正确样本数
        for index, correct in enumerate(flags):  # 逐条生成
            record_id = f"base-{category}-{index:03d}"  # 基础样本编号
            records.append(_make_answerable_record(record_id, category, correct, rng, False))  # 加入基础样本
    for index in range(40):  # 40 条不可回答样本
        category = CATEGORIES[index % len(CATEGORIES)]  # 轮转分桶
        refused = index < 10  # 其中 10 条拒答
        if refused:  # 拒答样本
            pred = None  # 没有预测字母
            pred_text = "I cannot answer from the image."  # 拒答文本
        else:  # 未拒答的不可回答样本
            pred = rng.choice(OPTIONS)  # 幻觉式预测
            pred_text = f"The answer is {pred}."  # 幻觉作答文本
        records.append(  # 加入不可回答样本
            {  # 记录字典
                "id": f"unans-{index:03d}",  # 样本编号
                "category": category,  # 分桶
                "answer": None,  # 没有标准答案
                "pred": pred,  # 预测字母或空
                "pred_text": pred_text,  # 预测文本
                "answerable": False,  # 不可回答
                "refused": refused,  # 是否拒答
                "is_trap": False,  # 不是陷阱样本
                "subset": "main",  # 主评测集
            }  # 结束记录
        )  # 结束追加
    for index in range(15):  # 15 条答对的 chart 陷阱
        record_id = f"trap-chart-{index:03d}"  # 陷阱样本编号
        records.append(_make_answerable_record(record_id, "chart", True, rng, True))  # 答对陷阱
    for index in range(5):  # 5 条答错的 ocr 陷阱
        record_id = f"trap-ocr-{index:03d}"  # 陷阱样本编号
        records.append(_make_answerable_record(record_id, "ocr", False, rng, True))  # 答错陷阱
    return records  # 返回主评测集


def make_circular_records(seed: int = 0, n: int = 200, num_options: int = 4, skill: float = 0.5, bias: float = 0.9) -> list[dict]:  # 生成 circular eval 数据
    """模拟答案位置偏斜且模型偏爱首个选项的评测集。"""
    rng = random.Random(seed)  # 固定随机源
    answer_weights = [0.0, 0.7, 0.2, 0.1]  # 正确选项位置严重偏向 B
    records = []  # 结果列表
    for index in range(n):  # 逐题生成
        answer_idx = rng.choices([0, 1, 2, 3], weights=answer_weights, k=1)[0]  # 偏斜的正确答案位置
        good = rng.random() < skill  # 是否具备真实解题能力
        positions = []  # 各旋转下的预测位置
        for rotation in range(num_options):  # 四个选项循环旋转
            if good:  # 有解题能力时
                position = (answer_idx - rotation) % num_options  # 选到正确答案所在位置
            elif rng.random() < bias:  # 无解题能力但位置偏置发作
                position = 0  # 总选第一个位置
            else:  # 其余情况随机猜
                position = rng.randrange(num_options)  # 随机位置
            positions.append(position)  # 记录该旋转下的预测位置
        records.append({"id": f"circ-{index:03d}", "subset": "circular", "answer_idx": answer_idx, "rot_pred_pos": positions})  # 保存记录
    return records  # 返回 circular 数据集


def answerable_records(records: list[dict]) -> list[dict]:  # 筛选可回答记录
    """只保留 answerable=True 的记录。"""
    return [record for record in records if record.get("answerable", True)]  # 生成子集


def accuracy(records: list[dict]) -> float:  # 计算准确率
    """在可回答记录上计算准确率，拒答按错误处理。"""
    selected = answerable_records(records)  # 可回答子集
    if not selected:  # 空集保护
        return 0.0  # 约定值为 0
    correct = 0  # 正确计数
    for record in selected:  # 逐条判断
        if not record.get("refused", False) and record.get("pred") == record.get("answer"):  # 未拒答且选对
            correct += 1  # 累加
    return correct / len(selected)  # 返回准确率


def per_category_accuracy(records: list[dict], categories: tuple[str, ...] = CATEGORIES) -> dict[str, float]:  # 计算分桶准确率
    """按 category 分层，没有样本的类别记为 0。"""
    result = {}  # 分桶结果
    for category in categories:  # 逐类别
        subset = [record for record in records if record.get("category") == category]  # 当前类别子集
        result[category] = accuracy(subset)  # 计算该类准确率
    return result  # 返回分桶结果


def macro_average(per_category: dict[str, float]) -> float:  # 计算宏平均
    """对各类别准确率取等权平均。"""
    if not per_category:  # 空字典保护
        return 0.0  # 返回 0
    return sum(per_category.values()) / len(per_category)  # 等权平均


def bootstrap_ci(records: list[dict], n_boot: int = 1000, confidence: float = 0.95, seed: int = 0) -> tuple[float, float, float]:  # bootstrap 置信区间
    """对可回答样本的有放回重采样，返回点估计与分位数区间。"""
    units = []  # 每条可回答记录的 0/1 正确性
    for record in records:  # 遍历记录
        if not record.get("answerable", True):  # 跳过不可回答
            continue  # 继续
        ok = int((not record.get("refused", False)) and record.get("pred") == record.get("answer"))  # 是否答对
        units.append(ok)  # 收集
    if not units:  # 空集保护
        return 0.0, 0.0, 0.0  # 返回零区间
    rng = random.Random(seed)  # 重采样随机源
    samples = []  # 每次重采样的准确率
    for _ in range(n_boot):  # 重复 bootstrap
        total = 0  # 本次抽样正确数
        for _ in range(len(units)):  # 有放回抽同样多的样本
            total += units[rng.randrange(len(units))]  # 累加抽到样本的正确性
        samples.append(total / len(units))  # 记录本次准确率
    samples.sort()  # 排序后取分位数
    low_index = int((1.0 - confidence) / 2.0 * (n_boot - 1))  # 下分位索引
    high_index = int((1.0 + confidence) / 2.0 * (n_boot - 1))  # 上分位索引
    return sum(units) / len(units), samples[low_index], samples[high_index]  # 点估计与 95% 区间


def refusal_stats(records: list[dict]) -> tuple[float, float]:  # 计算拒答率
    """返回全体拒答率与不可回答子集的拒答率。"""
    refused = sum(1 for record in records if record.get("refused", False))  # 全体拒答数
    unanswerable = [record for record in records if not record.get("answerable", True)]  # 不可回答子集
    unans_refused = sum(1 for record in unanswerable if record.get("refused", False))  # 不可回答且拒答数
    overall = refused / len(records) if records else 0.0  # 全体拒答率
    unans_rate = unans_refused / len(unanswerable) if unanswerable else 0.0  # 不可回答子集拒答率
    return overall, unans_rate  # 返回两项


def hallucination_rate(records: list[dict]) -> float:  # 计算简化幻觉率
    """不可回答却没有拒答的比例，作为简化的幻觉率。"""
    unanswerable = [record for record in records if not record.get("answerable", True)]  # 不可回答子集
    if not unanswerable:  # 空集保护
        return 0.0  # 返回 0
    hallucinated = sum(1 for record in unanswerable if not record.get("refused", False))  # 未拒答的不可回答数
    return hallucinated / len(unanswerable)  # 幻觉率


def circular_eval(records: list[dict], num_options: int = 4) -> tuple[float, float]:  # 普通评测与 circular eval
    """返回原始选项顺序与循环旋转后的准确率。"""
    if not records:  # 空集保护
        return 0.0, 0.0  # 返回零
    normal_correct = 0  # 原始顺序答对数
    circular_sum = 0  # 各旋转答对数之和
    for record in records:  # 逐题
        answer_idx = record["answer_idx"]  # 正确选项下标
        positions = record["rot_pred_pos"]  # 四个旋转下的预测位置
        if positions[0] % num_options == answer_idx:  # 原始顺序下是否答对
            normal_correct += 1  # 累加
        for rotation, position in enumerate(positions):  # 逐旋转映射回原选项
            circular_sum += int((position + rotation) % num_options == answer_idx)  # 映射后是否答对
    normal = normal_correct / len(records)  # 原始准确率
    circular = circular_sum / (len(records) * num_options)  # 循环平均准确率
    return normal, circular  # 返回两项


def judge_correct(record: dict, mode: str) -> bool:  # 单个 judge 判定
    """严格模式要求文本恰为字母，宽松模式抽取首个独立选项字母。"""
    if not record.get("answerable", True):  # 不可回答不参与
        return False  # 判错
    if record.get("refused", False):  # 拒答判错
        return False  # 判错
    text = str(record.get("pred_text", "")).strip().upper()  # 标准化预测文本
    answer = str(record.get("answer", "")).strip().upper()  # 标准化标准答案
    if mode == "strict":  # 严格 judge
        return text == answer  # 只接受纯字母
    match = re.search(r"\b[ABCD]\b", text)  # 宽松 judge 查找独立字母
    return match is not None and match.group(0) == answer  # 判断抽出的字母是否正确


def judge_accuracy(records: list[dict], mode: str = "strict") -> float:  # judge 口径准确率
    """在可回答记录上按指定 judge 模式计算准确率。"""
    selected = answerable_records(records)  # 可回答子集
    if not selected:  # 空集保护
        return 0.0  # 返回 0
    correct = sum(1 for record in selected if judge_correct(record, mode))  # 判定为正确的数量
    return correct / len(selected)  # 返回准确率


def judge_disagreement(records: list[dict]) -> float:  # 两种 judge 的分歧率
    """严格与宽松 judge 给出不同判定的可回答样本比例。"""
    selected = answerable_records(records)  # 可回答子集
    if not selected:  # 空集保护
        return 0.0  # 返回 0
    disagree = sum(1 for record in selected if judge_correct(record, "strict") != judge_correct(record, "lenient"))  # 分歧数
    return disagree / len(selected)  # 返回分歧率


def trap_analysis(records: list[dict]) -> dict:  # 总分不变但分桶变差
    """比较移除/加入 20 条陷阱样本前后的总准确率、宏平均和分桶准确率。"""
    selected = answerable_records(records)  # 只看可回答记录
    base = [record for record in selected if not record.get("is_trap", False)]  # 基础样本
    traps = [record for record in selected if record.get("is_trap", False)]  # 陷阱样本
    base_categories = per_category_accuracy(base)  # 基础分桶
    all_categories = per_category_accuracy(selected)  # 加入陷阱后的分桶
    return {  # 返回对照
        "n_trap": len(traps),  # 陷阱样本数
        "base_total": accuracy(base),  # 基础总准确率
        "all_total": accuracy(selected),  # 加入陷阱后的总准确率
        "base_macro": macro_average(base_categories),  # 基础宏平均
        "all_macro": macro_average(all_categories),  # 加入陷阱后的宏平均
        "base_categories": base_categories,  # 基础分桶
        "all_categories": all_categories,  # 加入陷阱后的分桶
    }  # 结束返回


def torch_accuracy(records: list[dict]) -> float:  # 用 PyTorch 张量重算可回答集准确率
    """与 accuracy 相同口径：拒答算错；用于交叉校验张量聚合与纯 Python 聚合一致。"""
    selected = answerable_records(records)  # 可回答子集
    if not selected:  # 空集保护
        return 0.0  # 约定返回 0
    flags = []  # 每条样本的正确性旗标（1.0/0.0）
    for record in selected:  # 逐条记录
        ok = (not record.get("refused", False)) and record.get("pred") == record.get("answer")  # 是否答对
        flags.append(float(ok))  # 收集旗标
    tensor = torch.tensor(flags, dtype=torch.float32)  # 构造一维浮点张量
    return float(tensor.mean().item())  # 返回张量均值
