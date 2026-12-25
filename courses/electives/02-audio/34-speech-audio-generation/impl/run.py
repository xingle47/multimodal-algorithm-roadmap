"""Train the tiny TTS model on synthetic phoneme/spectrum pairs.

Run from the repository root with:
    .venv\\Scripts\\python courses\\electives\\02-audio\\34-speech-audio-generation\\impl\\run.py
"""

from pathlib import Path  # pathlib 提供跨平台路径操作
import sys  # sys 用于把 impl 目录加入 import 搜索路径
import time  # time 用来测量一次完整运行的耗时
import torch  # 导入 PyTorch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 确保从同目录导入 core.py
from core import FRAMES_PER_STEP, N_MELS, N_PHONEMES, TinyAttentionTTS, make_prototypes, make_toy_batch  # 导入模型、常量和数据函数


def count_parameters(model: torch.nn.Module) -> int:  # 统计可训练参数总量
    return sum(parameter.numel() for parameter in model.parameters())  # numel 是每个参数张量的元素数


def frame_errors(  # 计算有效帧上的重建误差，忽略填充位置
    pred_frames: torch.Tensor,  # (B,T,2,n_mels) 模型预测
    target_frames: torch.Tensor,  # (B,T,2,n_mels) 真实目标
    lengths: torch.Tensor,  # (B,) 每条样本的有效解码步数
) -> tuple[float, float]:  # 返回 MSE 和 MAE
    steps = target_frames.size(1)  # 最大解码步数
    valid = torch.arange(steps, device=target_frames.device).unsqueeze(0) < lengths.unsqueeze(1)  # 有效步
    mask = valid[:, :, None, None].to(target_frames.dtype)  # 广播成帧级掩码
    denominator = mask.sum() * FRAMES_PER_STEP * target_frames.size(-1)  # 有效元素总数
    diff = pred_frames - target_frames  # 逐元素误差
    mse = ((diff ** 2) * mask).sum() / denominator  # 均方误差
    mae = (diff.abs() * mask).sum() / denominator  # 平均绝对误差
    return mse.item(), mae.item()  # 转成 Python 数值便于打印


def evaluate(  # 对比教师强制重建与自回归生成
    model: TinyAttentionTTS,  # 已训练的模型
    prototypes: torch.Tensor,  # 音素原型
    generator: torch.Generator,  # 固定的评测数据生成器
    device: torch.device,  # 设备
    batch_size: int = 256,  # 评测样本数
    max_len: int = 16,  # 与训练一致的音素序列最大长度
) -> dict[str, float]:  # 返回指标字典
    model.eval()  # 关闭 dropout
    with torch.no_grad():  # 评测不需要梯度
        src, target, lengths = make_toy_batch(prototypes, batch_size, generator, max_len=max_len, device=device)  # 固定评测数据
        teacher = model.teacher_inputs(target)  # 教师强制输入（右移的真实帧）
        tf_frames, stop_logits, weights = model(src, teacher)  # 教师强制前向
        ar_frames, stop_probs = model.generate(src, max_steps=target.size(1))  # 自回归生成同样步数
        zero_frames = torch.zeros_like(target)  # 预测全零的基线
    tf_mse, tf_mae = frame_errors(tf_frames, target, lengths)  # 教师强制误差
    ar_mse, ar_mae = frame_errors(ar_frames, target, lengths)  # 自回归误差
    zero_mse, _ = frame_errors(zero_frames, target, lengths)  # 全零基线误差
    steps = target.size(1)  # 最大步数
    valid = torch.arange(steps, device=device).unsqueeze(0) < lengths.unsqueeze(1)  # 有效步
    expected = torch.arange(steps, device=device).unsqueeze(0)  # 第 t 步最应关注第 t 个音素
    hard_alignment = weights.argmax(dim=-1)  # 注意力最大权重对应的音素下标
    alignment_accuracy = ((hard_alignment == expected) & valid).float().sum() / valid.float().sum()  # 对齐准确率
    last_prob = stop_probs.gather(1, (lengths - 1).unsqueeze(1)).squeeze(1)  # 真实最后一步的停止概率
    stop_hits = stop_probs > 0.5  # 超过阈值视为预测停止
    any_hit = stop_hits.any(dim=1)  # 是否在最大步数内预测过停止
    first_hit = stop_hits.float().argmax(dim=1) + 1  # 第一次预测停止的位置（1 起计）
    predicted_lengths = torch.where(any_hit, first_hit, torch.full_like(lengths, steps))  # 没有命中就按最大步数
    length_mae = (predicted_lengths - lengths).abs().float().mean().item()  # 长度预测平均绝对误差
    exact_length = (predicted_lengths == lengths).float().mean().item()  # 长度完全正确的比例
    sample_true = int(lengths[0].item())  # 第 0 条样本真实步数
    sample_pred = int(predicted_lengths[0].item())  # 第 0 条样本预测步数
    sample_attention = hard_alignment[0, :sample_true].tolist()  # 第 0 条样本逐步注意力位置
    print(f"eval src={tuple(src.shape)} target={tuple(target.shape)} tf_frames={tuple(tf_frames.shape)} ar_frames={tuple(ar_frames.shape)}")  # 打印张量形状
    print(f"sample_true_steps={sample_true} sample_pred_steps={sample_pred}")  # 对比一条样本的长度
    print(f"sample_attention_argmax={sample_attention}")  # 观察注意力是否大致从左到右
    return {  # 返回所有评测指标
        "tf_mse": tf_mse,  # 教师强制 MSE
        "tf_mae": tf_mae,  # 教师强制 MAE
        "ar_mse": ar_mse,  # 自回归 MSE
        "ar_mae": ar_mae,  # 自回归 MAE
        "zero_mse": zero_mse,  # 全零基线 MSE
        "alignment_accuracy": alignment_accuracy.item(),  # 注意力对齐准确率
        "stop_prob_at_last": last_prob.mean().item(),  # 真实末尾的平均停止概率
        "length_mae": length_mae,  # 预测步数 MAE
        "exact_length": exact_length,  # 步数完全匹配的比例
    }  # 结束指标字典


def main() -> None:  # 实验入口
    start = time.perf_counter()  # 记录开始时间
    seed = 1337  # 固定随机种子
    torch.manual_seed(seed)  # 固定参数初始化和 dropout 的随机性
    if torch.cuda.is_available():  # 如果 GPU 可用
        torch.cuda.manual_seed_all(seed)  # 同时固定所有 GPU 的随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择 GPU 或 CPU
    prototypes = make_prototypes(seed=7)  # 固定的 toy 音素频谱原型
    train_generator = torch.Generator().manual_seed(seed + 1)  # 训练数据生成器
    eval_generator = torch.Generator().manual_seed(seed + 2)  # 评测数据生成器
    model = TinyAttentionTTS(dropout=0.1).to(device)  # 构建模型并移动到设备
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)  # Adam 优化器
    batch_size = 32  # 每步 batch 大小
    train_steps = 300  # 训练步数；toy 任务无需大规模训练
    max_len = 16  # 音素序列最大长度；比默认的 10 更难，便于观察曝光偏差
    print(f"device={device} seed={seed} params={count_parameters(model):,}")  # 打印设备和参数量
    print(f"task=toy_phoneme_to_spectrum n_phonemes={N_PHONEMES} n_mels={N_MELS} frames_per_step={FRAMES_PER_STEP} max_len={max_len}")  # 打印任务规模
    print(f"train_steps={train_steps} batch_size={batch_size} lr=0.002 dropout=0.1")  # 打印训练配置
    src, target, lengths = make_toy_batch(prototypes, batch_size, train_generator, max_len=max_len, device=device)  # 先取一个 batch 看形状
    teacher = model.teacher_inputs(target)  # 构造教师强制输入
    print(f"src={tuple(src.shape)} target={tuple(target.shape)} lengths={tuple(lengths.shape)} teacher_inputs={tuple(teacher.shape)}")  # 打印输入目标形状
    model.train()  # 切到训练模式，pre-net dropout 生效
    for step in range(train_steps):  # 逐 step 训练
        src, target, lengths = make_toy_batch(prototypes, batch_size, train_generator, max_len=max_len, device=device)  # 采样合成 batch
        teacher = model.teacher_inputs(target)  # 右移目标帧，作为解码器输入
        pred_frames, stop_logits, _ = model(src, teacher)  # 教师强制前向
        total, frame_loss, stop_loss = model.loss(pred_frames, stop_logits, target, lengths)  # 计算 L1 与停止损失
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        total.backward()  # 反向传播
        optimizer.step()  # 更新参数
        if step == 0 or (step + 1) % 100 == 0:  # 周期性打印，观察是否收敛
            print(f"step={step:04d} total={total.item():.4f} frame_l1={frame_loss.item():.4f} stop_bce={stop_loss.item():.4f}")  # 训练日志
    metrics = evaluate(model, prototypes, eval_generator, device, max_len=max_len)  # 固定评测集上对比 TF 与 AR
    print("--- evaluation ---")  # 分隔线
    print(f"zero_baseline_mse={metrics['zero_mse']:.4f}")  # 全零预测的基线误差
    print(f"teacher_forced_mse={metrics['tf_mse']:.4f} teacher_forced_mae={metrics['tf_mae']:.4f}")  # 教师强制误差
    print(f"autoregressive_mse={metrics['ar_mse']:.4f} autoregressive_mae={metrics['ar_mae']:.4f}")  # 自回归误差
    print(f"alignment_accuracy={metrics['alignment_accuracy']:.4f}")  # 注意力对齐准确率
    print(f"stop_prob_at_last={metrics['stop_prob_at_last']:.4f} length_mae={metrics['length_mae']:.4f} exact_length={metrics['exact_length']:.4f}")  # 停止头和长度指标
    elapsed = time.perf_counter() - start  # 总耗时
    print(f"elapsed_s={elapsed:.2f}")  # 打印运行耗时


if __name__ == "__main__":  # 只有直接执行脚本时才运行
    main()  # 开始实验
