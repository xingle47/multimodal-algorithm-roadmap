"""验证手写音频特征与 CTC，并比较 log-Mel / 原始波形与噪声增强的影响（合成数据）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import math  # 频率计算
import sys  # 调整模块搜索路径
import time  # 计时
from pathlib import Path  # 路径处理

import torch  # 导入 PyTorch
import torch.nn.functional as F  # 函数式接口

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从同目录导入 core
from core import (  # 导入本目录实现
    AudioClassifier,  # 1D-conv 分类器
    ctc_greedy_decode,  # CTC 贪心解码
    ctc_loss_manual,  # 手写 CTC 前向
    frame_signal,  # 分帧
    hanning_window,  # Hanning 窗
    log_mel_spectrogram,  # log-Mel 特征
    mel_center_frequencies,  # Mel 中心频率
    stft_power,  # STFT 功率谱
    synthetic_tones,  # 合成音频数据
    total_params,  # 参数量
)  # 结束导入

SEED = 0  # 固定随机种子
SAMPLE_RATE = 16000  # 采样率
DURATION = 0.5  # 音频时长（秒）
N_MELS = 40  # Mel bin 数
CLS_STEPS = 250  # 分类器训练步数
BATCH_SIZE = 64  # batch 大小
TEST_NOISES = (0.0, 0.5, 1.0)  # 测试噪声强度


def feature_check() -> None:  # 波形 -> 帧 -> STFT -> Mel 形状与峰值验证
    """验证分帧、Hanning、STFT、Mel、log-Mel 的形状与频率峰值。"""  # 函数说明
    t = torch.arange(int(SAMPLE_RATE * DURATION), dtype=torch.float32) / SAMPLE_RATE  # 时间轴
    freqs = [300.0, 600.0, 1200.0]  # 三个纯音频率
    waves = torch.stack([torch.sin(2.0 * math.pi * f * t) for f in freqs])  # (3,T)
    frames = frame_signal(waves[:2], 400, 160)  # (2,51,400)
    power = stft_power(waves, n_fft=1024)  # (3,51,513)
    log_mel = log_mel_spectrogram(waves, sample_rate=SAMPLE_RATE, n_fft=1024, n_mels=N_MELS)  # (3,51,40)
    hann_diff = (hanning_window(400) - torch.hann_window(400)).abs().max().item()  # 与 torch 窗对比
    print(f"frames: wave={tuple(waves.shape)} frames={tuple(frames.shape)} hop=160")  # 分帧形状
    print(f"stft: power={tuple(power.shape)} n_fft=1024 hann_max_diff={hann_diff:.2e}")  # STFT 形状
    print(f"logmel: {tuple(log_mel.shape)} n_mels={N_MELS}")  # log-Mel 形状
    fft_bins = power.mean(dim=1).argmax(dim=-1)  # (3,) 平均谱峰值 bin
    fft_peaks = [round(float(b * SAMPLE_RATE / 1024), 1) for b in fft_bins]  # 转 Hz
    mel_bins = log_mel.mean(dim=1).argmax(dim=-1)  # (3,) 平均 log-Mel 峰值 bin
    centers = mel_center_frequencies(SAMPLE_RATE, N_MELS)  # (40,)
    mel_peaks = [round(float(centers[b]), 1) for b in mel_bins]  # Mel 峰值中心 Hz
    print(f"pure tones {freqs}: stft_peak_hz={fft_peaks} mel_peak_hz={mel_peaks}")  # 频率峰值验证


def rhythm_check() -> None:  # 幅度调制节奏与噪声下的 log-Mel 验证
    """用 4/8Hz 调幅纯音检查 log-Mel 时间包络是否保留节奏（含加噪）。"""  # 函数说明
    t = torch.arange(int(SAMPLE_RATE * DURATION), dtype=torch.float32) / SAMPLE_RATE  # 时间轴
    centers = mel_center_frequencies(SAMPLE_RATE, N_MELS)  # Mel 中心频率
    center_bin = int((centers - 600.0).abs().argmin())  # 最接近 600Hz 的 Mel bin
    results = []  # 估计结果
    for rate, noise in ((4.0, 0.0), (8.0, 0.0), (4.0, 0.35)):  # 测试节奏与噪声
        carrier = torch.sin(2.0 * math.pi * 600.0 * t)  # 600Hz 载波
        envelope = 0.5 + 0.5 * torch.sin(2.0 * math.pi * rate * t)  # 调幅包络
        wave = carrier * envelope + noise * torch.randn(t.shape)  # 加噪波形
        feats = log_mel_spectrogram(wave.unsqueeze(0), sample_rate=SAMPLE_RATE, n_mels=N_MELS)  # (1,F,40)
        profile = feats[0, :, center_bin]  # 该 Mel bin 的时间能量
        profile = profile - profile.mean()  # 去直流
        spectrum = torch.fft.rfft(profile, n=512).abs()  # 零填充 FFT
        freqs = torch.fft.rfftfreq(512, d=160.0 / SAMPLE_RATE)  # 频率轴（帧率 100fps）
        peak = float(freqs[1:][spectrum[1:].argmax()])  # 去掉直流后的峰值频率
        results.append(f"rate={rate:.0f}Hz/noise={noise:.2f}->{peak:.1f}Hz")  # 记录估计
    print("rhythm: " + " ".join(results))  # 打印节奏验证


def ctc_check() -> None:  # CTC 一致性与解码检查
    """手写 CTC 前向与 torch.nn.functional.ctc_loss 对比。"""  # 函数说明
    torch.manual_seed(SEED)  # 固定随机 logits
    logits = torch.randn(4, 20, 6)  # (N,T,C)
    log_probs = F.log_softmax(logits, dim=-1)  # (N,T,C)
    targets = torch.tensor([1, 2, 3, 2, 2, 4, 1, 5, 5, 3, 5])  # 拼接目标
    input_lengths = torch.tensor([20, 16, 18, 12])  # 有效帧数
    target_lengths = torch.tensor([3, 2, 1, 5])  # 目标长度
    manual = ctc_loss_manual(log_probs, targets, input_lengths, target_lengths)  # 手写前向
    reference = F.ctc_loss(log_probs.transpose(0, 1), targets, input_lengths, target_lengths, blank=0, reduction="none")  # PyTorch CTC
    diff = (manual - reference).abs().max().item()  # 最大绝对误差
    print(f"ctc: log_probs={tuple(log_probs.shape)} manual={[round(v, 4) for v in manual.tolist()]} ref={[round(v, 4) for v in reference.tolist()]} max_abs_diff={diff:.2e}")  # 一致性
    log_probs_example = torch.full((1, 6, 4), -10.0)  # 手工构造 6 帧 4 类
    path = [0, 1, 1, 0, 2, 0]  # blank, A, A, blank, B, blank
    for frame, token in enumerate(path):  # 逐帧设为确定路径
        log_probs_example[0, frame, token] = 0.0  # 该帧近乎 one-hot
    target_example = torch.tensor([1, 2])  # 目标 A B
    manual_example = ctc_loss_manual(log_probs_example, target_example, torch.tensor([6]), torch.tensor([2]))  # 手写 loss
    ref_example = F.ctc_loss(log_probs_example.transpose(0, 1), target_example, torch.tensor([6]), torch.tensor([2]), blank=0, reduction="none")  # PyTorch loss
    greedy = ctc_greedy_decode(log_probs_example)  # 贪心解码
    print(f"ctc example: greedy={greedy} manual={manual_example.tolist()} ref={ref_example.tolist()}")  # 重复合并与 blank


def extract_log_mel(waveforms: torch.Tensor, batch_size: int = 128) -> torch.Tensor:  # 批量提取 log-Mel
    """返回 (N,n_mels,F) 的 log-Mel 特征。"""  # 函数说明
    chunks = []  # 收集各 batch
    for start in range(0, waveforms.size(0), batch_size):  # 分批
        batch = waveforms[start:start + batch_size]  # 当前 batch
        feats = log_mel_spectrogram(batch, SAMPLE_RATE, n_mels=N_MELS)  # (B,F,n_mels)
        chunks.append(feats.transpose(1, 2))  # (B,n_mels,F)
    return torch.cat(chunks, dim=0)  # (N,n_mels,F)


def train_classifier(name: str, features_train: torch.Tensor, labels_train: torch.Tensor, test_features: list[torch.Tensor], labels_test: torch.Tensor, in_channels: int, kernels: tuple[int, int, int], strides: tuple[int, int, int], device: torch.device) -> None:  # 训练一个 1D-conv 分类器
    """标准化训练特征，训练后在各噪声测试集上评估。"""  # 函数说明
    mean = features_train.mean()  # 训练特征均值
    std = features_train.std().clamp(min=1e-6)  # 训练特征标准差
    train_x = ((features_train - mean) / std).to(device)  # 标准化训练特征
    train_y = labels_train.to(device)  # 训练标签
    tests = [(((feats - mean) / std).to(device), labels_test.to(device)) for feats in test_features]  # 各噪声测试集
    torch.manual_seed(SEED)  # 固定初始化
    model = AudioClassifier(in_channels=in_channels, num_classes=3, hidden=32, kernels=kernels, strides=strides).to(device)  # 构建分类器
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)  # Adam 优化器
    losses = []  # 记录损失
    start = time.perf_counter()  # 开始计时
    for _ in range(CLS_STEPS):  # 训练循环
        index = torch.randint(0, train_x.size(0), (BATCH_SIZE,), device=device)  # 随机 batch
        logits = model(train_x[index])  # 前向
        loss = F.cross_entropy(logits, train_y[index])  # 分类交叉熵
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        losses.append(loss.item())  # 记录
    elapsed = time.perf_counter() - start  # 训练耗时
    model.eval()  # 评估模式
    with torch.no_grad():  # 评估不需要梯度
        train_acc = (model(train_x).argmax(dim=1) == train_y).float().mean().item()  # 训练 acc
        accs = [(model(feats).argmax(dim=1) == labels).float().mean().item() for feats, labels in tests]  # 各噪声 acc
    acc_text = " ".join(f"noise={noise:.1f}:acc={acc:.3f}" for noise, acc in zip(TEST_NOISES, accs))  # 拼成一行
    print(f"clf {name} params={total_params(model)} train_loss={sum(losses[-20:]) / 20:.4f} train_acc={train_acc:.3f} {acc_text} time={elapsed:.2f}s")  # 打印指标


def main() -> None:  # 主实验
    torch.manual_seed(SEED)  # 固定全局种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device} seed={SEED} sr={SAMPLE_RATE} hop=160 n_mels={N_MELS}")  # 打印配置
    feature_check()  # 频谱特征验证
    rhythm_check()  # 节奏保留验证
    ctc_check()  # CTC 一致性检查
    train_clean, label_train = synthetic_tones(512, sample_rate=SAMPLE_RATE, duration=DURATION, noise_std=0.0, seed=SEED)  # 干净训练音频
    train_noisy, _ = synthetic_tones(512, sample_rate=SAMPLE_RATE, duration=DURATION, noise_std=0.3, seed=SEED)  # 同一底音加噪训练
    test_waves = []  # 各噪声等级测试音频
    label_test = None  # 测试标签（各等级底音相同）
    for noisy in TEST_NOISES:  # 逐噪声等级
        waves, labels = synthetic_tones(256, sample_rate=SAMPLE_RATE, duration=DURATION, noise_std=noisy, seed=SEED + 1)  # 同一底音
        test_waves.append(waves)  # 收集波形
        label_test = labels  # 各等级标签相同
    print(f"synth: train_clean={tuple(train_clean.shape)} train_noisy={tuple(train_noisy.shape)} test={tuple(test_waves[0].shape)} classes=3")  # 数据形状
    mel_tests = [extract_log_mel(waves) for waves in test_waves]  # log-Mel 测试特征
    raw_tests = [waves.unsqueeze(1) for waves in test_waves]  # 原始波形测试特征
    mel_clean = extract_log_mel(train_clean)  # 干净 log-Mel
    mel_noisy = extract_log_mel(train_noisy)  # 加噪 log-Mel
    train_classifier("logmel-clean", mel_clean, label_train, mel_tests, label_test, N_MELS, (5, 3, 3), (2, 2, 2), device)  # 干净训练的 log-Mel
    train_classifier("logmel-noisy", mel_noisy, label_train, mel_tests, label_test, N_MELS, (5, 3, 3), (2, 2, 2), device)  # 加噪训练的 log-Mel
    train_classifier("raw-clean", train_clean.unsqueeze(1), label_train, raw_tests, label_test, 1, (25, 9, 5), (16, 8, 4), device)  # 干净训练的原始波形
    train_classifier("raw-noisy", train_noisy.unsqueeze(1), label_train, raw_tests, label_test, 1, (25, 9, 5), (16, 8, 4), device)  # 加噪训练的原始波形


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
