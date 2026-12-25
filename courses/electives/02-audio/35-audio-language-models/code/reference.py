# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""音频-语言对比学习(InfoNCE)与音频特征量化机制实验，全部使用合成音频。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import math  # sin/cos 与 pi
import torch  # 导入 PyTorch
from torch import nn  # 导入网络模块
import torch.nn.functional as F  # 导入函数式接口

SAMPLE_RATE = 8000  # 合成音频采样率
DURATION = 0.5  # 每个音频时长(秒)
NUM_FREQS = 4  # 基频档数
NUM_BEATS = 2  # 节奏档数
NUM_CLASSES = NUM_FREQS * NUM_BEATS  # 类别数
FREQS = (120.0, 240.0, 480.0, 960.0)  # 四个基频
BEATS = (2.0, 5.0)  # 两个节奏(每秒脉冲数)
FREQ_WORDS = ("tone_low", "tone_mid", "tone_high", "tone_vhigh")  # 频率文本词
BEAT_WORDS = ("beat_slow", "beat_fast")  # 节奏文本词
VOCAB = {word: i + 1 for i, word in enumerate(FREQ_WORDS + BEAT_WORDS)}  # 词表，0 留给 padding
VOCAB_SIZE = len(VOCAB) + 1  # 词表大小
CLASS_TEXTS = tuple([(FREQ_WORDS[c // NUM_BEATS], BEAT_WORDS[c % NUM_BEATS]) for c in range(NUM_CLASSES)])  # 每类两词文本


def synthesize_waveform(freq: float, beat: float, noise_std: float, generator: torch.Generator) -> torch.Tensor:  # 合成单个音频事件
    """基频正弦 + 节奏包络 + 加性高斯噪声，返回 (samples,) 波形。"""  # 函数说明
    num = int(SAMPLE_RATE * DURATION)  # 采样点数
    t = torch.arange(num, dtype=torch.float32) / SAMPLE_RATE  # 时间轴(秒)
    envelope = 0.5 * (1.0 + torch.sin(2.0 * math.pi * beat * t))  # 节奏包络
    tone = torch.sin(2.0 * math.pi * freq * t) + 0.3 * torch.sin(4.0 * math.pi * freq * t)  # 基频与二次谐波
    waveform = (0.3 + 0.7 * envelope) * tone  # 用包络调制音调
    waveform = waveform + noise_std * torch.randn(num, generator=generator)  # 加性高斯噪声
    return waveform / waveform.abs().max().clamp(min=1e-6)  # 归一化幅度


def make_audio_dataset(samples_per_class: int, noise_std: float, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # 生成合成音频数据集
    """返回波形 (N,samples)、文本 token (N,2)、长度 (N,) 与类别 (N,)。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 独立随机数生成器
    waveforms = []  # 波形缓存
    labels = []  # 标签缓存
    for cls in range(NUM_CLASSES):  # 遍历类别
        freq = FREQS[cls // NUM_BEATS]  # 该类的基频
        beat = BEATS[cls % NUM_BEATS]  # 该类的节奏
        for _ in range(samples_per_class):  # 遍历该类样本
            waveforms.append(synthesize_waveform(freq, beat, noise_std, generator))  # 合成一个波形
            labels.append(cls)  # 记录类别
    wav = torch.stack(waveforms, dim=0)  # (N,samples)
    labels_t = torch.tensor(labels, dtype=torch.long)  # (N,)
    texts = torch.tensor([[VOCAB[w] for w in CLASS_TEXTS[c]] for c in labels], dtype=torch.long)  # (N,2) 文本 token
    lengths = torch.full((len(labels),), texts.size(1), dtype=torch.long)  # (N,) 文本长度
    return wav, texts, lengths, labels_t  # 返回波形、文本、长度、标签


def log_spectrogram(waveform: torch.Tensor, n_bands: int = 32) -> torch.Tensor:  # 波形转对数幅度谱
    """返回 (B,n_bands,T_frames) 的对数幅度谱。"""  # 函数说明
    window = torch.hann_window(256, device=waveform.device)  # STFT 窗
    spec = torch.stft(waveform, n_fft=256, hop_length=64, window=window, return_complex=True)  # (B,F,T)
    mag = spec.abs()  # 幅度谱
    mag = mag.transpose(1, 2).contiguous()  # (B,T,F) 以便沿频率池化
    mag = F.adaptive_avg_pool1d(mag, n_bands)  # 频率维压到 n_bands
    mag = mag.transpose(1, 2).contiguous()  # (B,n_bands,T)
    return torch.log(mag + 1e-6)  # 对数幅度


class AudioEncoder(nn.Module):  # 小音频编码器
    """二维卷积编码器，把对数谱映射为 L2 归一化向量。"""  # 类说明
    def __init__(self, hidden: int = 16, embed_dim: int = 48) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.conv1 = nn.Conv2d(1, hidden, kernel_size=3, padding=1)  # 第一层 3x3 卷积
        self.conv2 = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1)  # 第二层 3x3 卷积
        self.pool = nn.AdaptiveAvgPool2d((4, 4))  # 固定输出 4x4
        self.proj = nn.Linear(hidden * 16, embed_dim)  # 线性投影到嵌入空间

    def forward(self, spec: torch.Tensor) -> torch.Tensor:  # 前向
        x = spec.unsqueeze(1)  # (B,1,bands,T)
        x = F.relu(self.conv1(x))  # 卷积激活
        x = F.relu(self.conv2(x))  # 卷积激活
        x = self.pool(x)  # (B,hidden,4,4)
        x = x.flatten(1)  # (B,hidden*16)
        return F.normalize(self.proj(x), dim=-1)  # (B,embed_dim)


class TextEncoder(nn.Module):  # 小文本编码器
    """词嵌入 + 掩码均值池化 + 投影，输出 L2 归一化向量。"""  # 类说明
    def __init__(self, embed_dim: int = 48) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.embed = nn.Embedding(VOCAB_SIZE, 32, padding_idx=0)  # 词嵌入，padding 为 0
        self.proj = nn.Linear(32, embed_dim)  # 投影到联合空间

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:  # 文本前向
        h = self.embed(tokens)  # (B,L,32)
        if lengths is not None:  # 有长度时做掩码均值
            mask = (torch.arange(tokens.size(1), device=tokens.device)[None, :] < lengths[:, None]).float()  # (B,L)
            mask = mask.unsqueeze(-1)  # (B,L,1)
            pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)  # (B,32)
        else:  # 无长度时直接平均
            pooled = h.mean(dim=1)  # (B,32)
        return F.normalize(self.proj(pooled), dim=-1)  # (B,embed_dim)


def info_nce(audio: torch.Tensor, text: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:  # 对称多正例 InfoNCE
    """同类样本互为多个正例的 InfoNCE，返回双向平均损失。"""  # 函数说明
    logits = audio @ text.t() / temperature  # (B,B) 相似度
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()  # 数值稳定
    same = labels[:, None] == labels[None, :]  # (B,B) 同类掩码
    row_logp = logits - torch.logsumexp(logits, dim=1, keepdim=True)  # 按行归一化
    row_loss = -(row_logp * same.float()).sum(dim=1) / same.float().sum(dim=1).clamp(min=1.0)  # audio→text 损失
    col_logp = logits - torch.logsumexp(logits, dim=0, keepdim=True)  # 按列归一化
    col_loss = -(col_logp * same.float()).sum(dim=0) / same.float().sum(dim=0).clamp(min=1.0)  # text→audio 损失
    return 0.5 * (row_loss.mean() + col_loss.mean())  # 双向平均


@torch.no_grad()  # 检索不记录梯度
def audio_to_text_r1(audio_emb: torch.Tensor, text_prototypes: torch.Tensor, labels: torch.Tensor) -> float:  # 计算 audio→text R@1
    """在后验文本原型上做最近邻检索，返回 top-1 准确率。"""  # 函数说明
    sim = audio_emb @ text_prototypes.t()  # (B,C)
    pred = sim.argmax(dim=1)  # 检索到的类别
    return (pred == labels).float().mean().item()  # R@1


class VectorQuantizer(nn.Module):  # 向量量化器
    """最近邻码本 + 直通估计，返回量化特征与 VQ 损失。"""  # 类说明
    def __init__(self, num_codes: int = 64, dim: int = 8, commitment: float = 0.25) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.codebook = nn.Embedding(num_codes, dim)  # 可学习码本
        self.commitment = commitment  # 承诺损失权重

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]:  # 量化前向
        dist = torch.cdist(z, self.codebook.weight)  # (N,K) 距离
        idx = dist.argmin(dim=1)  # (N,) 最近码字
        q = self.codebook(idx)  # (N,dim) 量化向量
        loss = F.mse_loss(q, z.detach()) + self.commitment * F.mse_loss(z, q.detach())  # 码本损失 + 承诺损失
        z_q = z + (q - z).detach()  # 直通估计
        usage = int(idx.unique().numel())  # 被使用的码字数
        return z_q, q, loss, usage, idx  # 返回五项


class FeatureAutoencoder(nn.Module):  # 音频帧特征自编码器
    """可选 VQ 的 MLP 自编码器，用于对比连续与离散表示。"""  # 类说明
    def __init__(self, in_dim: int = 32, latent_dim: int = 8, discrete: bool = False, num_codes: int = 64) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.discrete = discrete  # 是否离散
        self.encoder = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Linear(32, latent_dim))  # 编码器
        self.quantizer = VectorQuantizer(num_codes, latent_dim) if discrete else None  # 可选量化器
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 32), nn.ReLU(), nn.Linear(32, in_dim))  # 解码器

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:  # 前向
        z = self.encoder(x)  # (B,latent_dim) 连续隐变量
        vq_loss = x.new_zeros(())  # 默认量化损失
        usage = 0  # 默认码本使用数
        if self.discrete:  # 离散分支
            z_q, q, vq_loss, usage, _ = self.quantizer(z)  # 量化
            z = z_q  # 使用直通量化特征
        recon = self.decoder(z)  # (B,in_dim) 重建
        return recon, vq_loss, usage, z  # 返回重建、量化损失、使用数、隐变量


@torch.no_grad()  # 评估不记录梯度
def quantization_error(autoencoder: FeatureAutoencoder, x: torch.Tensor) -> float:  # 计算连续隐变量到码字的距离
    """返回 ||z - q||^2 的均值，连续模型返回 0。"""  # 函数说明
    if not autoencoder.discrete:  # 连续模型无量化误差
        return 0.0  # 直接返回 0
    z = autoencoder.encoder(x)  # 连续隐变量
    dist = torch.cdist(z, autoencoder.quantizer.codebook.weight)  # (N,K)
    idx = dist.argmin(dim=1)  # 最近码字
    q = autoencoder.quantizer.codebook(idx)  # 量化向量
    return (z - q).pow(2).mean().item()  # 量化误差
