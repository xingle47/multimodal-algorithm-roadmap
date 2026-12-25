# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""语音识别机制：分帧/Hanning/STFT/Mel/log-Mel、手写 CTC 前向与 1D-conv 分类器。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import math  # sin/pi
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 函数式接口


def hanning_window(length: int) -> torch.Tensor:  # 手写 Hanning 窗
    """周期 Hanning 窗 w[n]=0.5-0.5*cos(2*pi*n/length)。"""  # 函数说明
    n = torch.arange(length, dtype=torch.float32)  # 0..length-1
    return 0.5 - 0.5 * torch.cos(2.0 * math.pi * n / length)  # 周期 Hanning


def frame_signal(waveform: torch.Tensor, frame_length: int, hop_length: int) -> torch.Tensor:  # 分帧
    """对 (B,T) 波形中心补零后按 hop 切帧，返回 (B,F,frame_length)。"""  # 函数说明
    if waveform.ndim == 1:  # 单条波形
        waveform = waveform.unsqueeze(0)  # (1,T)
    pad = frame_length // 2  # 中心填充，保证帧数 = 1 + T//hop
    padded = F.pad(waveform, (pad, pad))  # 两侧补零
    return padded.unfold(-1, frame_length, hop_length)  # (B,F,frame_length)


def stft_power(waveform: torch.Tensor, n_fft: int = 512, win_length: int = 400, hop_length: int = 160) -> torch.Tensor:  # STFT 功率谱
    """返回 (B,F,n_fft//2+1) 的功率谱，内部使用手写分帧与 Hanning 窗。"""  # 函数说明
    frames = frame_signal(waveform, win_length, hop_length)  # (B,F,win_length)
    window = hanning_window(win_length).to(frames.device)  # (win_length,)
    spectrum = torch.fft.rfft(frames * window, n=n_fft, dim=-1)  # (B,F,n_fft//2+1) 复数
    power = spectrum.real.pow(2) + spectrum.imag.pow(2)  # 功率谱
    return power  # (B,F,n_fft//2+1)


def hz_to_mel(freq: torch.Tensor) -> torch.Tensor:  # Hz -> Mel (HTK)
    """HTK Mel 刻度。"""  # 函数说明
    return 2595.0 * torch.log10(1.0 + freq / 700.0)  # HTK 公式


def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:  # Mel -> Hz (HTK)
    """HTK Mel 逆变换。"""  # 函数说明
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)  # 逆变换


def mel_filterbank(sample_rate: int = 16000, n_fft: int = 512, n_mels: int = 40, fmin: float = 20.0, fmax: float | None = None) -> torch.Tensor:  # Mel 三角滤波器组
    """返回 (n_mels, n_fft//2+1) 的 HTK Mel 滤波器组。"""  # 函数说明
    if fmax is None:  # 默认到 Nyquist
        fmax = sample_rate / 2.0  # Nyquist 频率
    mel_min = hz_to_mel(torch.tensor(fmin))  # Mel 域下限
    mel_max = hz_to_mel(torch.tensor(fmax))  # Mel 域上限
    mel_points = torch.linspace(mel_min, mel_max, n_mels + 2)  # n_mels+2 个等距 Mel 点
    hz_points = mel_to_hz(mel_points)  # 转回 Hz
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)  # FFT 频率轴
    bank = torch.zeros(n_mels, n_fft // 2 + 1)  # 结果矩阵
    for m in range(n_mels):  # 逐个三角滤波器
        lower = hz_points[m]  # 左端频率
        center = hz_points[m + 1]  # 中心频率
        upper = hz_points[m + 2]  # 右端频率
        up = (fft_freqs - lower) / (center - lower)  # 上升沿
        down = (upper - fft_freqs) / (upper - center)  # 下降沿
        bank[m] = torch.clamp(torch.minimum(up, down), min=0.0)  # 三角形响应
    return bank  # (n_mels, n_fft//2+1)


def mel_center_frequencies(sample_rate: int = 16000, n_mels: int = 40, fmin: float = 20.0, fmax: float | None = None) -> torch.Tensor:  # Mel 滤波器中心频率
    """返回每个 Mel 滤波器的中心频率（Hz）。"""  # 函数说明
    if fmax is None:  # 默认到 Nyquist
        fmax = sample_rate / 2.0  # Nyquist 频率
    mel_min = hz_to_mel(torch.tensor(fmin))  # Mel 域下限
    mel_max = hz_to_mel(torch.tensor(fmax))  # Mel 域上限
    centers = torch.linspace(mel_min, mel_max, n_mels + 2)[1:-1]  # 去掉两端
    return mel_to_hz(centers)  # 返回 Hz


def log_mel_spectrogram(waveform: torch.Tensor, sample_rate: int = 16000, n_fft: int = 512, win_length: int = 400, hop_length: int = 160, n_mels: int = 40, fmin: float = 20.0) -> torch.Tensor:  # 对数 Mel 频谱
    """返回 (B,F,n_mels)，即每帧 log-Mel 能量。"""  # 函数说明
    power = stft_power(waveform, n_fft, win_length, hop_length)  # (B,F,257)
    bank = mel_filterbank(sample_rate, n_fft, n_mels, fmin).to(power.device)  # (n_mels,257)
    mel = power @ bank.transpose(0, 1)  # (B,F,n_mels)
    return torch.log(torch.clamp(mel, min=1e-6))  # (B,F,n_mels)


def ctc_loss_manual(log_probs: torch.Tensor, targets: torch.Tensor, input_lengths: torch.Tensor, target_lengths: torch.Tensor, blank: int = 0) -> torch.Tensor:  # 手写 CTC 前向算法
    """log_probs (N,T,C)，targets 为拼接标签；返回每个样本的 -log P(y|x)。"""  # 函数说明
    losses = []  # 每个样本的损失
    offset = 0  # 拼接目标偏移
    for n in range(log_probs.size(0)):  # 逐样本
        length = int(target_lengths[n])  # 目标长度 L
        labels = targets[offset:offset + length].tolist()  # 当前样本目标
        offset += length  # 移动偏移
        frames = int(input_lengths[n])  # 有效帧数 T
        states = 2 * length + 1  # 扩展状态数 2L+1
        ext = [blank] * states  # 扩展标签序列
        for i, label in enumerate(labels):  # 交错填入真实标签
            ext[2 * i + 1] = label  # 奇数位是标签
        alpha = [[float("-inf")] * states for _ in range(frames)]  # (T,S) 对数前向概率
        alpha[0][0] = float(log_probs[n, 0, blank])  # t=0 停在 blank
        if length > 0:  # 有目标时
            alpha[0][1] = float(log_probs[n, 0, ext[1]])  # t=0 走到第一个标签
        for t in range(1, frames):  # 时间步推进
            for s in range(states):  # 状态推进
                candidates = [alpha[t - 1][s]]  # 停在原状态
                if s >= 1:  # 可从前一状态来
                    candidates.append(alpha[t - 1][s - 1])  # 来自 s-1
                if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:  # 跳过 blank 的条件
                    candidates.append(alpha[t - 1][s - 2])  # 来自 s-2
                previous = torch.logsumexp(torch.tensor(candidates, dtype=torch.float64), dim=0).item()  # 对数求和
                alpha[t][s] = previous + float(log_probs[n, t, ext[s]])  # 加上发射概率
        if length > 0:  # 有目标时
            end = torch.logsumexp(torch.tensor([alpha[frames - 1][states - 1], alpha[frames - 1][states - 2]], dtype=torch.float64), dim=0)  # 两种结束状态
        else:  # 空目标
            end = torch.tensor(alpha[frames - 1][states - 1], dtype=torch.float64)  # 只能停在 blank
        losses.append((-end).float())  # 取负对数概率
    return torch.stack(losses)  # (N,)


def ctc_greedy_decode(log_probs: torch.Tensor, blank: int = 0) -> list[list[int]]:  # CTC 贪心解码
    """逐帧 argmax，合并连续重复并去掉 blank。"""  # 函数说明
    tokens = log_probs.argmax(dim=-1)  # (N,T)
    decoded = []  # 解码结果
    for row in tokens:  # 逐样本
        sequence = []  # 当前样本的 token
        previous = None  # 上一帧 token
        for token in row.tolist():  # 逐帧
            if token != previous and token != blank:  # 去重与去 blank
                sequence.append(token)  # 保留有效 token
            previous = token  # 更新上一帧
        decoded.append(sequence)  # 保存
    return decoded  # list[list[int]]


def synthetic_tones(num_samples: int = 512, classes: tuple[float, ...] = (300.0, 600.0, 1200.0), sample_rate: int = 16000, duration: float = 0.5, noise_std: float = 0.1, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:  # 合成音频数据
    """每类一个载波频率 + 随机节奏幅度调制 + 高斯噪声，返回波形与标签。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定数据生成
    num_classes = len(classes)  # 类别数
    labels = torch.randint(0, num_classes, (num_samples,), generator=generator)  # 随机类别
    length = int(sample_rate * duration)  # 每段采样点数
    t = torch.arange(length, dtype=torch.float32) / sample_rate  # 时间轴 (T,)
    base_freqs = torch.tensor(classes, dtype=torch.float32)[labels]  # 每个样本的基频
    jitter = 1.0 + 0.03 * torch.randn(num_samples, generator=generator)  # 频率微扰
    freq = base_freqs * jitter  # 实际频率 (N,)
    phase = torch.rand(num_samples, generator=generator) * 2.0 * math.pi  # 随机初相
    rhythm_rate = torch.tensor([4.0, 8.0])[torch.randint(0, 2, (num_samples,), generator=generator)]  # 随机节奏
    rhythm_phase = torch.rand(num_samples, generator=generator) * 2.0 * math.pi  # 节奏初相
    carrier = torch.sin(2.0 * math.pi * freq[:, None] * t[None, :] + phase[:, None])  # (N,T) 载波
    envelope = 0.5 + 0.5 * torch.sin(2.0 * math.pi * rhythm_rate[:, None] * t[None, :] + rhythm_phase[:, None])  # (N,T) 幅度包络
    waveform = carrier * envelope  # (N,T) 调制信号
    waveform = waveform + noise_std * torch.randn(waveform.shape, generator=generator)  # 加高斯噪声
    return waveform, labels  # 返回波形与标签


class AudioClassifier(nn.Module):  # 小 1D-conv 分类器
    """卷积下采样 + 全局平均池化 + 线性分类头。"""  # 类说明

    def __init__(self, in_channels: int, num_classes: int = 3, hidden: int = 32, kernels: tuple[int, int, int] = (5, 3, 3), strides: tuple[int, int, int] = (2, 2, 2)) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        layers = []  # 卷积层列表
        channels = in_channels  # 当前输入通道
        for index, (kernel, stride) in enumerate(zip(kernels, strides)):  # 逐层构建
            out_channels = hidden if index == 0 else hidden * 2  # 第一层后扩到 2*hidden
            layers.append(nn.Conv1d(channels, out_channels, kernel, stride=stride, padding=kernel // 2))  # 1D 卷积
            layers.append(nn.ReLU())  # 非线性
            channels = out_channels  # 更新通道数
        self.net = nn.Sequential(*layers)  # 卷积主干
        self.head = nn.Linear(channels, num_classes)  # 分类头

    def forward(self, features: torch.Tensor) -> torch.Tensor:  # (B,C,T) -> (B,classes)
        h = self.net(features)  # (B,channels,T')
        pooled = h.mean(dim=-1)  # (B,channels) 全局平均池化
        return self.head(pooled)  # (B,classes)


def total_params(model: nn.Module) -> int:  # 统计参数量
    return sum(p.numel() for p in model.parameters())  # 累加可训练参数
