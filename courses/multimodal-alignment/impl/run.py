"""训练一个很小的图像条件语言模型，比较 SFT 与 DPO 的偏好统计。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
from copy import deepcopy  # 复制一份初始模型作为冻结 reference
from pathlib import Path  # 定位同目录的 core.py
import sys  # 修改 import 路径
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 导入损失函数

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 让 run.py 可以直接导入 core

from core import (  # noqa: E402
    TinyCaptionLM,  # 图像条件字符级 LM
    build_candidate_ids,  # 四个颜色词的字符编号
    build_vocab,  # 字符表
    dpo_objective,  # DPO 目标
    evaluate_candidates,  # 四个候选词的准确率与 KL
    preference_stats,  # chosen/rejected 偏好准确率
)  # 导入结束

COLOR_WORDS = ("cyan", "gold", "gray", "pink")  # 合成图像对应的四个颜色词
COLOR_RGB = torch.tensor(  # 四个颜色词的 RGB 原型
    [[0.0, 0.85, 0.85], [0.9, 0.7, 0.1], [0.5, 0.5, 0.5], [0.9, 0.3, 0.5]],  # 每个颜色占一行
    dtype=torch.float32,  # 浮点类型，用于加噪声后形成图像
)  # 张量构造结束


def make_batch(batch_size: int, generator: torch.Generator, device: torch.device):  # 生成合成图像与偏好对
    labels = torch.randint(0, len(COLOR_WORDS), (batch_size,), generator=generator)  # 抽真实颜色类别
    base = COLOR_RGB[labels].to(device).unsqueeze(-1).unsqueeze(-1)  # 得到 (B,3,1,1) 的纯色图
    noise = 0.18 * torch.randn(batch_size, 3, 16, 16, generator=generator).to(device)  # 在 CPU 生成噪声后搬到目标设备
    images = (base + noise).clamp(0.0, 1.0)  # 扩张到 16x16 的合成图像，形状 (B,3,16,16)
    rejected_labels = (labels + torch.randint(1, len(COLOR_WORDS), (batch_size,), generator=generator)) % len(COLOR_WORDS)  # 随机选一个错误颜色
    return images, labels.to(device), rejected_labels.to(device)  # 返回图像、正确标签和错误标签


def main():  # 实验入口
    torch.manual_seed(0)  # 固定 PyTorch 随机种子
    if torch.cuda.is_available():  # 有 CUDA 时固定 CUDA 种子
        torch.cuda.manual_seed_all(0)  # 固定所有 GPU 种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    stoi = build_vocab()  # 构造字符词表
    candidate_ids = build_candidate_ids(stoi).to(device)  # (4,5) 的四个候选回答
    policy = TinyCaptionLM(len(stoi)).to(device)  # 可训练的策略模型
    reference = deepcopy(policy).eval()  # 冻结的初始模型作为 reference
    for parameter in reference.parameters():  # 冻结 reference 的所有参数
        parameter.requires_grad_(False)  # 不允许 reference 接收梯度
    policy_optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-3, weight_decay=0.0)  # 策略优化器
    generator = torch.Generator().manual_seed(7)  # 数据生成器固定种子
    batch_size = 32  # 每个 batch 的合成图文对数量
    pre_steps = 80  # 先用正确判断做一点 warm-up，避免模型完全随机
    sft_optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-3)  # 预热阶段复用 AdamW
    for step in range(pre_steps):  # 作用：给策略一个非随机起点，便于观察 DPO loss
        images, labels, rejected_labels = make_batch(batch_size, generator, device)  # 采样一批数据
        candidate_scores = [policy.sequence_logprobs(images, candidate_ids[index].unsqueeze(0).expand(batch_size, -1)) for index in range(len(COLOR_WORDS))]  # 四个候选词的整句 log 概率
        logits = torch.stack(candidate_scores, dim=1)  # (B,4) 候选词分数
        loss = F.cross_entropy(logits, labels)  # 以真实颜色词为监督
        sft_optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向传播
        sft_optimizer.step()  # 更新策略
    eval_generator = torch.Generator().manual_seed(1)  # 固定验证数据生成器
    eval_images, eval_labels, _ = make_batch(256, eval_generator, device)  # 固定一批验证图像与真实类别
    before = evaluate_candidates(policy, reference, eval_images, candidate_ids, eval_labels)  # 预热后的基线准确率与 KL
    dpo_steps = 160  # DPO 训练步数
    last_loss = torch.tensor(0.0, device=device)  # 保存最近一次 loss
    last_margin = torch.tensor(0.0, device=device)  # 保存最近一次隐式 reward margin
    for step in range(dpo_steps):  # 逐 batch 做 DPO 更新
        images, labels, rejected_labels = make_batch(batch_size, generator, device)  # 采样图像、chosen 与 rejected 类别
        chosen_ids = candidate_ids[labels].to(device)  # (B,5) chosen 回答
        rejected_ids = candidate_ids[rejected_labels].to(device)  # (B,5) rejected 回答
        loss, margin, chosen_reward, rejected_reward = dpo_objective(policy, reference, images, chosen_ids, rejected_ids, beta=0.1)  # 计算隐式奖励与 DPO loss
        policy_optimizer.zero_grad(set_to_none=True)  # 清空策略梯度
        loss.backward()  # 对 DPO loss 反向传播
        policy_optimizer.step()  # 更新策略
        last_loss = loss.detach()  # 记录 loss
        last_margin = margin  # 记录平均 margin
        if step % 40 == 0 or step == dpo_steps - 1:  # 周期性打印训练状态
            print(f"dpo_step={step:03d} loss={loss.item():.4f} reward_margin={margin.item():.4f}")  # 观察偏好 margin 是否上升
    pref_accuracy, raw_margin = preference_stats(policy, eval_images, candidate_ids[eval_labels], candidate_ids[(eval_labels + 1) % len(COLOR_WORDS)])  # 固定用下一个颜色作为 rejected
    accuracy, reference_accuracy, kl = evaluate_candidates(policy, reference, eval_images, candidate_ids, eval_labels)  # 计算四个候选词上的准确率与 KL
    print(f"device={device} vocab={len(stoi)} params={sum(p.numel() for p in policy.parameters())}")  # 打印运行配置
    print(f"warm_start_accuracy={before[0]:.4f} reference_accuracy={before[1]:.4f} kl={before[2]:.4f}")  # 打印 warm-up 后起点
    print(f"dpo_accuracy={accuracy:.4f} reference_accuracy={reference_accuracy:.4f} kl={kl:.4f}")  # 打印 DPO 后准确率与偏差
    print(f"preference_accuracy={pref_accuracy:.4f} chosen_minus_rejected_logprob={raw_margin:.4f}")  # 打印偏好统计
    print(f"last_dpo_loss={last_loss.item():.4f} last_reward_margin={last_margin.item():.4f}")  # 打印最后一个 batch 的 loss
    print("note=合成颜色图、4个等长候选词；指标仅用于验证 DPO 机制，不代表真实 VLM 对齐效果")  # 明确 toy 范围


if __name__ == "__main__":  # 只在直接执行时运行
    main()  # 开始实验
