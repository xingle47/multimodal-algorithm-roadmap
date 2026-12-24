"""P0 基础诊断脚本：4 个选择题模块（20 题）+ 1 个代码手写模块（5 题）。

用法（在仓库根目录运行）：
    .venv\\Scripts\\python.exe courses\\p0-diagnostic\\impl\\diagnostic.py
    .venv\\Scripts\\python.exe courses\\p0-diagnostic\\impl\\diagnostic.py --answers "B,A,..."
    .venv\\Scripts\\python.exe courses\\p0-diagnostic\\impl\\diagnostic.py --show
    .venv\\Scripts\\python.exe courses\\p0-diagnostic\\impl\\diagnostic.py --code

规则：每个模块 5 题，>= 80%（4/5）为通过；补课顺序和代码题签名见 docs/foundations.md。
代码题写在 courses/required/01-basic-diagnostics/01-p0-diagnostic/impl/self_check.py，不要直接 import core.py。
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SELF_CHECK_PATH = Path(__file__).resolve().parent / "self_check.py"
ANSWER_LETTERS = "ABCD"
PASS_RATIO = 0.8
MODULE_ORDER = ["数学基础", "PyTorch 训练", "评测与统计", "形状与显存", "代码手写"]
REMEDIATION_ORDER = ["数学基础", "PyTorch 训练", "代码手写", "评测与统计", "形状与显存"]

QUESTIONS = [
    # ---------- 数学基础 ----------
    {
        "module": "数学基础",
        "question": "logits z ∈ R^{N×C}，标签 y，L 是 batch 平均交叉熵。∂L/∂z 是？",
        "options": ["p - y", "(p - y) / N", "(y - p) / N", "p ⊙ y"],
        "answer": 1,
        "explanation": "单个样本 ∂L_i/∂z = p - y；对 batch 平均后除以 N。",
    },
    {
        "module": "数学基础",
        "question": "x ∈ R^{8×3} 与 b ∈ R^{3} 相加（广播）后的形状是？",
        "options": ["(3,)", "(8,)", "(8, 3)", "报错"],
        "answer": 2,
        "explanation": "b 沿 batch 维广播成 (8, 3)，逐元素相加。",
    },
    {
        "module": "数学基础",
        "question": "Q、K 形状均为 (B,H,T,d)，attention 分数 QKᵀ/√d 的形状是？",
        "options": ["(B,H,T,d)", "(B,T,T)", "(B,H,T,T)", "(B,H,d,d)"],
        "answer": 2,
        "explanation": "Q [B,H,T,d] @ Kᵀ [B,H,d,T] → [B,H,T,T]；每个 head 一张 T×T 注意力矩阵。",
    },
    {
        "module": "数学基础",
        "question": "对 one-hot 真标签 p，交叉熵 CE(p,q) 与 KL(p‖q) 的关系是？",
        "options": ["CE = KL − H(p)", "CE = KL，因为 H(p)=0", "KL = CE + H(p) 且 H(p)>0", "两者无关"],
        "answer": 1,
        "explanation": "KL = CE − H(p)；one-hot 的熵 H(p)=0，所以 CE = KL = -log q_y。",
    },
    {
        "module": "数学基础",
        "question": "链式法则 y=f(x)、L=g(y) 时，dL/dx 等于？",
        "options": ["dL/dy · dy/dx", "dL/dy + dy/dx", "dy/dx · dx/dL", "只有标量 x 才成立"],
        "answer": 0,
        "explanation": "反向传播就是链式法则：dL/dx = dL/dy · dy/dx（向量情形是雅可比矩阵相乘）。",
    },
    # ---------- PyTorch 训练 ----------
    {
        "module": "PyTorch 训练",
        "question": "标准一步训练的正确顺序是？",
        "options": [
            "forward → zero_grad → backward → step",
            "zero_grad → forward → loss → backward → step",
            "zero_grad → backward → forward → step",
            "forward → backward → step → zero_grad",
        ],
        "answer": 1,
        "explanation": "先清空上一步梯度，再前向算 loss、反向传播，最后更新参数。",
    },
    {
        "module": "PyTorch 训练",
        "question": "验证循环用 model.eval() + torch.no_grad() 的主要目的是？",
        "options": [
            "关闭 dropout、停止 BN 统计更新，并且不构建计算图，省显存",
            "把学习率自动设为 0",
            "清空模型权重",
            "让验证 loss 一定下降",
        ],
        "answer": 0,
        "explanation": "eval() 切换 dropout/BN 行为；no_grad() 不建图、不保存激活，减少显存和耗时。",
    },
    {
        "module": "PyTorch 训练",
        "question": "Adam 的 m_t 和 v_t 分别估计什么？",
        "options": [
            "m 是梯度平方均值，v 是梯度均值",
            "m 是梯度一阶矩（均值），v 是梯度平方的一阶矩",
            "m 是权重范数，v 是梯度范数",
            "两者都是动量，没有区别",
        ],
        "answer": 1,
        "explanation": "m 是一阶矩（梯度均值），v 是二阶矩（梯度平方均值）；bias correction 修初期的零偏。",
    },
    {
        "module": "PyTorch 训练",
        "question": "AdamW 与 Adam + L2（weight_decay 进梯度）的关键区别是？",
        "options": [
            "AdamW 解耦 weight decay，不进入 m/v 动量",
            "AdamW 不用二阶矩",
            "AdamW 只支持 SGD",
            "两者完全等价",
        ],
        "answer": 0,
        "explanation": "AdamW 把 decay 直接作用在参数上：W ← W − lr·λ·W，再走 Adam 更新，不污染梯度矩估计。",
    },
    {
        "module": "PyTorch 训练",
        "question": "梯度累积 K 步、希望等价于 K 倍 batch 的平均梯度，通常怎么写？",
        "options": [
            "先把 loss 除以 K 再 backward，每 K 步 step 一次",
            "把 loss 乘以 K 再 backward",
            "连续 backward K 次并 step K 次",
            "不需要 backward，只累加 loss",
        ],
        "answer": 0,
        "explanation": "K 个小 batch 的 loss 各除以 K 再累加梯度，等于 K 倍 batch 的平均梯度；每 K 步 optimizer.step() 一次并 zero_grad。",
    },
    # ---------- 评测与统计 ----------
    {
        "module": "评测与统计",
        "question": "把测试集反复用于挑超参，主要问题是什么？",
        "options": [
            "测试集太小",
            "测试信息泄漏到模型选择，测试指标偏乐观",
            "会降低训练速度",
            "没有任何影响",
        ],
        "answer": 1,
        "explanation": "测试集应只在最后用一次；反复看测试指标调参等于把测试集变成了验证集。",
    },
    {
        "module": "评测与统计",
        "question": "bootstrap 置信区间在重采样什么？",
        "options": ["模型参数", "评测样本（有放回）", "训练轮数", "学习率"],
        "answer": 1,
        "explanation": "bootstrap 对评测样本做有放回重采样，估计统计量（如均值/准确率）的抽样分布。",
    },
    {
        "module": "评测与统计",
        "question": "宏平均（macro）与微平均（micro）的区别是？",
        "options": [
            "宏平均每类等权，不受大类支配",
            "微平均每类等权",
            "两者永远相同",
            "宏平均只统计错例",
        ],
        "answer": 0,
        "explanation": "macro 先算每类指标再平均（每类等权）；micro 把所有样本混在一起算，受样本多的类支配。",
    },
    {
        "module": "评测与统计",
        "question": "MMBench 等评测中的 circular eval（选项循环移位）主要缓解什么？",
        "options": ["选项位置偏差", "图像分辨率低", "模型参数量太大", "训练数据太少"],
        "answer": 0,
        "explanation": "模型可能偏好某些选项字母/位置；把正确选项循环移位后多次评测，可减少位置偏差。",
    },
    {
        "module": "评测与统计",
        "question": "95% 置信区间更严谨的含义是？",
        "options": [
            "真值有 95% 概率落在该区间内",
            "重复采样下约 95% 的这种区间会覆盖真值",
            "测试集准确率有 95% 概率正确",
            "模型在 95% 的样本上正确",
        ],
        "answer": 1,
        "explanation": "频率学派解释：固定真值，区间随样本变化；长期重复采样时约 95% 的区间覆盖真值。",
    },
    # ---------- 形状与显存 ----------
    {
        "module": "形状与显存",
        "question": "7B 参数模型，BF16 权重（不含激活/优化器）约多少显存？",
        "options": ["7 GB", "14 GB", "28 GB", "56 GB"],
        "answer": 1,
        "explanation": "BF16 每个参数 2 字节：7e9 × 2 ≈ 14 GB。",
    },
    {
        "module": "形状与显存",
        "question": "KV cache 显存公式（层数 L、KV head 数 H_kv、head_dim d、batch B、序列 T、dtype 字节数 b）是？",
        "options": [
            "2·L·H_kv·d·B·T·b",
            "L·H_kv·d·B·T·b",
            "2·L·H_q·d·B·T·b（H_q 是 query head 数）",
            "4·L·H_kv·d·B·T·b",
        ],
        "answer": 0,
        "explanation": "K 和 V 各一份，共 2 份；每份 L 层 × H_kv × d × B × T × b 字节。",
    },
    {
        "module": "形状与显存",
        "question": "GQA（Grouped-Query Attention）相对 MHA 的改动是？",
        "options": [
            "多个 query head 共享一组 K/V head，减少 KV cache 和带宽",
            "query head 也只剩 1 个",
            "把 attention 变成近似算法",
            "把层数减半",
        ],
        "answer": 0,
        "explanation": "GQA 让若干 query head 共享一个 KV head（MQA 是极端情况 1 个）；query head 数不变。",
    },
    {
        "module": "形状与显存",
        "question": "FlashAttention 主要优化什么？",
        "options": [
            "近似 softmax 减少 FLOPs",
            "分块减少 HBM 读写、降低显存占用，数学上等价",
            "把 FP32 换成 FP16 才更快",
            "只加速训练，不加速推理",
        ],
        "answer": 1,
        "explanation": "FlashAttention 是 IO-aware 的精确 attention：不把 T×T 矩阵写回 HBM；不是近似算法。",
    },
    {
        "module": "形状与显存",
        "question": "自回归 decode 阶段（batch=1）通常受什么限制？",
        "options": [
            "compute-bound，FLOPs 不够",
            "memory bandwidth-bound，要读权重和 KV cache",
            "磁盘 IO-bound",
            "与序列长度无关",
        ],
        "answer": 1,
        "explanation": "每生成一个 token 都要把权重和不断增长的 KV cache 从显存读一遍；batch=1 时算力利用率低。",
    },
]


def _to_scalar(value) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"期望标量，实际形状 {tuple(value.shape)}")
        return float(value.detach().item())
    return float(value)


# ---------- 代码手写题检查 ----------


def check_softmax(fn):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(4, 7, generator=generator, dtype=torch.float64)
    out = fn(x)
    if not isinstance(out, torch.Tensor):
        return False, "返回值不是 torch.Tensor"
    if tuple(out.shape) != tuple(x.shape):
        return False, f"形状应为 {tuple(x.shape)}，实际 {tuple(out.shape)}"
    ref = torch.softmax(x, dim=-1)
    if not torch.allclose(out.to(torch.float64), ref, atol=1e-9, rtol=1e-7):
        return False, "与 torch.softmax(dim=-1) 不一致"
    rows = out.to(torch.float64).sum(dim=-1)
    if not torch.allclose(rows, torch.ones_like(rows), atol=1e-7):
        return False, "每行概率和不为 1"
    return True, ""


def check_cross_entropy(fn):
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(8, 5, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, 5, (8,), generator=generator)
    out = fn(logits, labels)
    ref = F.cross_entropy(logits, labels)
    if not math.isclose(_to_scalar(out), float(ref), rel_tol=1e-7, abs_tol=1e-9):
        return False, "与 F.cross_entropy 不一致"
    return True, ""


def check_linear_forward_backward(fn):
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(6, 3, generator=generator, dtype=torch.float64)
    weight = torch.randn(4, 3, generator=generator, dtype=torch.float64)
    bias = torch.randn(4, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, 4, (6,), generator=generator)
    weight_ref = weight.clone().requires_grad_(True)
    bias_ref = bias.clone().requires_grad_(True)
    loss_ref = F.cross_entropy(x @ weight_ref.t() + bias_ref, labels)
    loss_ref.backward()
    result = fn(x, weight, bias, labels)
    if not isinstance(result, (tuple, list)) or len(result) < 3:
        return False, "应返回 (loss, grad_weight, grad_bias)"
    loss, grad_weight, grad_bias = result[0], result[1], result[2]
    if not math.isclose(_to_scalar(loss), float(loss_ref.detach()), rel_tol=1e-7, abs_tol=1e-9):
        return False, "loss 与 autograd 不一致"
    if not torch.allclose(grad_weight.to(torch.float64), weight_ref.grad, atol=1e-7, rtol=1e-6):
        return False, "grad_weight 与 autograd 不一致"
    if not torch.allclose(grad_bias.to(torch.float64), bias_ref.grad, atol=1e-7, rtol=1e-6):
        return False, "grad_bias 与 autograd 不一致"
    return True, ""


def check_train_logistic(fn):
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(128, 2, generator=generator, dtype=torch.float32)
    y = ((x[:, 0] + 0.5 * x[:, 1]) > 0).long()
    result = fn(x, y, 200, 0.1, 0)
    if not isinstance(result, (tuple, list)) or len(result) < 3:
        return False, "应返回 (weight, bias, final_loss)"
    weight, bias, final_loss = result[0], result[1], result[2]
    if not (isinstance(weight, torch.Tensor) and isinstance(bias, torch.Tensor)):
        return False, "weight/bias 应为 torch.Tensor"
    if tuple(weight.shape) != (1, 2) or tuple(bias.shape) != (1,):
        return False, "weight 形状应为 (1, 2)，bias 形状应为 (1,)"
    if not math.isfinite(_to_scalar(final_loss)):
        return False, "final_loss 不是有限数"
    logits = x @ weight.detach().float().t() + bias.detach().float()
    loss = F.binary_cross_entropy_with_logits(logits, y.float().unsqueeze(1))
    if float(loss) >= 0.35:
        return False, f"训练后 loss={float(loss):.3f}，应 < 0.35（检查优化器/步数/标签）"
    return True, ""


def check_bootstrap_ci(fn):
    rng = np.random.default_rng(0)
    sample = rng.normal(1.0, 2.0, size=60)
    result = fn(sample, 1000, 0)
    if not isinstance(result, (tuple, list, np.ndarray)) or len(result) < 2:
        return False, "应返回 (low, high) 或 (low, high, mean)"
    low, high = float(result[0]), float(result[1])
    mean = float(sample.mean())
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        return False, "区间无效（low/high）"
    if not (low <= mean <= high):
        return False, f"样本均值 {mean:.4f} 不在区间 [{low:.4f}, {high:.4f}] 内"
    result2 = fn(sample, 1000, 0)
    if abs(float(result2[0]) - low) > 1e-9 or abs(float(result2[1]) - high) > 1e-9:
        return False, "相同 seed 两次结果不一致"
    bigger = np.tile(sample, 5)
    result_big = fn(bigger, 1000, 0)
    width_small = high - low
    width_big = float(result_big[1]) - float(result_big[0])
    if width_big >= width_small:
        return False, "样本变多后区间没有变窄"
    return True, ""


CODE_CHECKS = [
    ("softmax", check_softmax),
    ("cross_entropy", check_cross_entropy),
    ("linear_forward_backward", check_linear_forward_backward),
    ("train_logistic", check_train_logistic),
    ("bootstrap_ci", check_bootstrap_ci),
]


def load_self_check():
    if not SELF_CHECK_PATH.exists():
        return None, f"缺少 {SELF_CHECK_PATH.name}（按 docs/foundations.md 第 1 节手写）"
    try:
        spec = importlib.util.spec_from_file_location("p0_self_check", SELF_CHECK_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, ""
    except Exception as exc:
        return None, f"导入 self_check.py 失败：{type(exc).__name__}: {exc}"


def run_code_checks():
    module, err = load_self_check()
    print("\n== 代码手写题 ==")
    if module is None:
        print("  FAIL 全部 5 题：" + err)
        return [(name, False, err) for name, _ in CODE_CHECKS]
    results = []
    for name, check in CODE_CHECKS:
        fn = getattr(module, name, None)
        if not callable(fn):
            ok, msg = False, "未定义该函数"
        else:
            try:
                ok, msg = check(fn)
            except Exception as exc:
                ok, msg = False, f"{type(exc).__name__}: {exc}"
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"：{msg}"))
        results.append((name, ok, msg))
    return results


# ---------- 选择题 ----------


def run_quiz(provided):
    interactive = provided is None
    if interactive and not sys.stdin.isatty():
        print("非交互环境：请加 --answers \"B,A,...\" 传答案，或用 --show 只看题目。")
        return None
    choices = []
    for index, item in enumerate(QUESTIONS):
        correct_letter = ANSWER_LETTERS[item["answer"]]
        if interactive:
            print()
            print(f"[{index + 1}/{len(QUESTIONS)}] {item['module']}")
            print(item["question"])
            for label, option in zip(ANSWER_LETTERS, item["options"]):
                print(f"  {label}. {option}")
            try:
                raw = input("答案: ").strip().upper()
            except EOFError:
                raw = ""
            choice = raw[:1] if raw else ""
            if choice not in ANSWER_LETTERS:
                choice = ""
            ok = choice == correct_letter
            print("✓ 正确" if ok else f"✗ 正确答案是 {correct_letter}")
            if not ok:
                print("  解释：" + item["explanation"])
            choices.append(choice)
        else:
            raw = provided[index] if index < len(provided) else ""
            choice = raw.strip().upper()[:1]
            choices.append(choice if choice in ANSWER_LETTERS else "")
    return choices


def quiz_scores(choices):
    scores = {}
    for index, item in enumerate(QUESTIONS):
        module = item["module"]
        correct, total = scores.get(module, (0, 0))
        ok = choices[index] == ANSWER_LETTERS[item["answer"]]
        scores[module] = (correct + int(ok), total + 1)
    return scores


def report_wrong(choices):
    for index, item in enumerate(QUESTIONS):
        if choices[index] != ANSWER_LETTERS[item["answer"]]:
            print(
                f"- 第 {index + 1} 题（{item['module']}）：你选 {choices[index] or '空'}，"
                f"正确答案 {ANSWER_LETTERS[item['answer']]}。{item['explanation']}"
            )


def print_summary(quiz_scores_map, code_results, include_code):
    modules = dict(quiz_scores_map)
    if include_code:
        code_correct = sum(1 for _, ok, _ in code_results if ok)
        modules["代码手写"] = (code_correct, len(CODE_CHECKS))
    print("\n== 模块得分 ==")
    failed = []
    for module in MODULE_ORDER:
        if module not in modules:
            continue
        correct, total = modules[module]
        ratio = correct / total if total else 0.0
        passed = ratio >= PASS_RATIO
        print(f"  {module}: {correct}/{total} = {ratio * 100:.0f}% {'通过' if passed else '未通过'}")
        if not passed:
            failed.append(module)
    if not failed:
        print("\n全部模块 ≥ 80%：P0 通过。可以进入 L1 LLM 组件或 01 Transformer。")
        return
    ordered = [module for module in REMEDIATION_ORDER if module in failed]
    print("\n未通过模块的补课顺序：" + " → ".join(ordered))
    print("清单见 docs/foundations.md 第 2-3 节；补完 2 周后复测。")


def main() -> int:
    parser = argparse.ArgumentParser(description="P0 基础诊断：选择题 + 代码手写题")
    parser.add_argument("--answers", default="", help="20 个选择题答案，逗号或空格分隔，例如 B,A,C,...")
    parser.add_argument("--show", action="store_true", help="只打印题目（不含答案和解释）")
    parser.add_argument("--code", action="store_true", help="只运行代码手写题检查")
    parser.add_argument("--no-code", action="store_true", help="只做选择题，跳过代码题")
    args = parser.parse_args()

    if args.show:
        for index, item in enumerate(QUESTIONS, start=1):
            print(f"[{index}] {item['module']}：{item['question']}")
            for label, option in zip(ANSWER_LETTERS, item["options"]):
                print(f"    {label}. {option}")
        print("\n代码题函数签名见 docs/foundations.md 第 1 节。")
        return 0

    if args.code:
        results = run_code_checks()
        correct = sum(1 for _, ok, _ in results if ok)
        print(f"\n代码手写: {correct}/{len(results)}")
        return 0

    provided = None
    if args.answers.strip():
        tokens = [token for token in args.answers.replace(",", " ").split() if token]
        if len(tokens) != len(QUESTIONS):
            print(f"--answers 需要 {len(QUESTIONS)} 个答案，收到 {len(tokens)} 个。")
            return 2
        provided = tokens

    choices = run_quiz(provided)
    if choices is None:
        return 2
    scores = quiz_scores(choices)
    if provided is not None:
        print("\n== 错题回顾 ==")
        report_wrong(choices)
    code_results = [] if args.no_code else run_code_checks()
    print_summary(scores, code_results, include_code=not args.no_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
