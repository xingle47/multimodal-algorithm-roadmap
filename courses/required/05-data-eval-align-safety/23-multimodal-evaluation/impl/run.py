"""读取合成 JSONL 预测，计算分层指标、置信区间、circular eval、judge 敏感性与陷阱样本对照。"""
from __future__ import annotations  # 延迟类型注解求值
import os  # 关闭临时文件描述符
import sys  # 调整模块搜索路径
import tempfile  # 创建临时 JSONL
import time  # 计时
from pathlib import Path  # 解析本文件所在目录

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 把 impl 目录加入导入路径

import torch  # 导入 PyTorch 仅用于报告可用设备

from core import CATEGORIES  # 分桶名称
from core import accuracy  # 总准确率
from core import answerable_records  # 可回答子集
from core import bootstrap_ci  # 自助法置信区间
from core import circular_eval  # 选项循环评测
from core import hallucination_rate  # 幻觉率
from core import judge_accuracy  # judge 口径准确率
from core import judge_disagreement  # judge 分歧率
from core import load_jsonl  # 读 JSONL
from core import macro_average  # 宏平均
from core import make_circular_records  # 合成 circular 数据
from core import make_synthetic_records  # 合成主评测数据
from core import per_category_accuracy  # 分桶准确率
from core import refusal_stats  # 拒答率
from core import torch_accuracy  # 张量版准确率交叉校验
from core import trap_analysis  # 陷阱样本对照
from core import write_jsonl  # 写 JSONL


def main() -> None:  # 主实验
    """固定 seed，写临时 JSONL，读回后完成所有评测聚合演示。"""
    start = time.perf_counter()  # 开始计时
    seed = 0  # 固定随机种子
    device = torch.device("cpu")  # 本课指标在 CPU 上聚合，不依赖 GPU
    main_records = make_synthetic_records(seed=seed)  # 360 条主评测记录
    circular_records = make_circular_records(seed=seed)  # 200 条 circular 记录
    all_records = main_records + circular_records  # 合并后写入 JSONL
    file_descriptor, temp_path = tempfile.mkstemp(suffix=".jsonl")  # 创建临时文件
    os.close(file_descriptor)  # 关闭描述符以便后续读写
    write_jsonl(all_records, temp_path)  # 写 JSONL
    loaded = load_jsonl(temp_path)  # 从 JSONL 读回预测
    os.remove(temp_path)  # 清理临时文件
    loaded_main = [record for record in loaded if record.get("subset") == "main"]  # 主评测记录
    loaded_circular = [record for record in loaded if record.get("subset") == "circular"]  # circular 记录
    print(f"device={device} seed={seed} jsonl_total={len(loaded)} main={len(loaded_main)} circular={len(loaded_circular)}")  # 读入形状
    overall = accuracy(loaded_main)  # 总准确率
    per_category = per_category_accuracy(loaded_main)  # 分桶准确率
    macro = macro_average(per_category)  # 宏平均
    ci_mean, ci_low, ci_high = bootstrap_ci(loaded_main, n_boot=1000, seed=seed)  # bootstrap 区间
    refusal, unans_refusal = refusal_stats(loaded_main)  # 拒答率
    hallucination = hallucination_rate(loaded_main)  # 幻觉率
    print(f"main answerable={len(answerable_records(loaded_main))} overall_acc={overall:.4f} macro_acc={macro:.4f}")  # 总指标
    torch_overall = torch_accuracy(loaded_main)  # 用张量实现重算准确率
    print(f"torch_accuracy_check={torch_overall:.4f} equal_to_accuracy={abs(torch_overall - overall) < 1e-9}")  # 两种实现一致性
    print(f"bootstrap1000 mean={ci_mean:.4f} ci95=[{ci_low:.4f}, {ci_high:.4f}]")  # 置信区间
    print(f"per_category chart={per_category['chart']:.4f} ocr={per_category['ocr']:.4f} reasoning={per_category['reasoning']:.4f}")  # 分桶
    print(f"refusal_rate={refusal:.4f} unanswerable_refusal={unans_refusal:.4f} hallucination_rate={hallucination:.4f}")  # 拒答与幻觉
    trap = trap_analysis(loaded_main)  # 陷阱样本分析
    print(f"trap n={trap['n_trap']} total base={trap['base_total']:.4f} all={trap['all_total']:.4f} macro base={trap['base_macro']:.4f} all={trap['all_macro']:.4f}")  # 总分对照
    for category in CATEGORIES:  # 逐分桶打印陷阱影响
        print(f"trap_category {category:9s} base={trap['base_categories'][category]:.4f} all={trap['all_categories'][category]:.4f}")  # 分桶前后
    normal, circular = circular_eval(loaded_circular)  # 普通与循环评测
    print(f"circular_eval n={len(loaded_circular)} normal={normal:.4f} circular={circular:.4f}")  # 循环评测结果
    strict = judge_accuracy(loaded_main, "strict")  # 严格 judge
    lenient = judge_accuracy(loaded_main, "lenient")  # 宽松 judge
    disagreement = judge_disagreement(loaded_main)  # 两种 judge 分歧
    print(f"judge strict={strict:.4f} lenient={lenient:.4f} disagreement={disagreement:.4f}")  # judge 敏感性
    elapsed = time.perf_counter() - start  # 总耗时
    print(f"time={elapsed:.2f}s")  # 打印耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
