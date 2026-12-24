"""音频-语言对比学习与特征量化实验（合成数据，固定 seed，CPU 可跑）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改导入路径
import time  # 计时
from pathlib import Path  # 路径处理
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 导入函数式接口

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从本目录导入 core
from core import (  # 导入本目录实现
    AudioEncoder,  # 音频编码器
    CLASS_TEXTS,  # 每类规范文本
    FeatureAutoencoder,  # 特征自编码器
    NUM_CLASSES,  # 类别数
    TextEncoder,  # 文本编码器
    VOCAB,  # 词表
    audio_to_text_r1,  # audio→text R@1
    info_nce,  # InfoNCE 损失
    log_spectrogram,  # 波形转对数谱
    make_audio_dataset,  # 合成音频数据集
    quantization_error,  # 量化误差
)  # 结束导入


@torch.no_grad()  # 评估不记录梯度
def eval_r1(audio_enc: AudioEncoder, text_enc: TextEncoder, spec: torch.Tensor, labels: torch.Tensor) -> float:  # 评估 audio→text R@1
    """在每类的规范文本原型上做最近邻检索，返回 top-1。"""  # 函数说明
    audio_enc.eval()  # 评估模式
    text_enc.eval()  # 评估模式
    class_tokens = torch.tensor([[VOCAB[w] for w in CLASS_TEXTS[c]] for c in range(NUM_CLASSES)], device=spec.device)  # (C,2)
    class_lengths = torch.full((NUM_CLASSES,), class_tokens.size(1), device=spec.device, dtype=torch.long)  # (C,)
    prototypes = text_enc(class_tokens, class_lengths)  # (C,D) 文本原型
    audio = audio_enc(spec)  # (N,D) 音频嵌入
    return audio_to_text_r1(audio, prototypes, labels)  # 返回 R@1


def train_contrastive(audio_enc: AudioEncoder, text_enc: TextEncoder, spec: torch.Tensor, tokens: torch.Tensor, labels: torch.Tensor, steps: int = 300, batch_size: int = 64) -> None:  # 训练对比模型
    """用同类多正例 InfoNCE 联合训练音频与文本编码器。"""  # 函数说明
    optimizer = torch.optim.Adam(list(audio_enc.parameters()) + list(text_enc.parameters()), lr=1e-3)  # 联合优化器
    audio_enc.train()  # 音频编码器训练模式
    text_enc.train()  # 文本编码器训练模式
    for step in range(steps):  # 训练循环
        index = torch.randint(0, spec.size(0), (batch_size,), device=spec.device)  # 随机 batch
        audio = audio_enc(spec[index])  # (B,D)
        text = text_enc(tokens[index])  # (B,D)
        loss = info_nce(audio, text, labels[index], temperature=0.1)  # InfoNCE 损失
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        if step % 100 == 0 or step == steps - 1:  # 定期打印
            print(f"step={step:03d} contrastive_loss={loss.item():.4f}")  # 打印损失


def train_autoencoder(model: FeatureAutoencoder, frames: torch.Tensor, steps: int = 300, batch_size: int = 256) -> None:  # 训练自编码器
    """训练连续或离散的自编码器，目标是最小化重建 MSE(+VQ 损失)。"""  # 函数说明
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)  # 优化器
    model.train()  # 训练模式
    for step in range(steps):  # 训练循环
        index = torch.randint(0, frames.size(0), (batch_size,), device=frames.device)  # 随机 batch
        x = frames[index]  # (B,in_dim)
        recon, vq_loss, usage, z = model(x)  # 前向
        loss = F.mse_loss(recon, x) + vq_loss  # 重建损失 + VQ 损失
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device}")  # 打印设备
    start = time.perf_counter()  # 开始计时
    train_wav, train_tokens, train_lengths, train_labels = make_audio_dataset(64, 0.2, 11)  # 每类 64 条训练音频
    test_wav, _, _, test_labels = make_audio_dataset(16, 0.2, 22)  # 每类 16 条干净测试音频
    noisy_wav, _, _, noisy_labels = make_audio_dataset(16, 0.6, 33)  # 每类 16 条高噪测试音频
    train_spec = log_spectrogram(train_wav).to(device)  # (N,bands,T) 训练对数谱
    test_spec = log_spectrogram(test_wav).to(device)  # 干净测试对数谱
    noisy_spec = log_spectrogram(noisy_wav).to(device)  # 高噪测试对数谱
    train_tokens = train_tokens.to(device)  # 训练文本 token 移入设备
    train_labels = train_labels.to(device)  # 训练标签移入设备
    test_labels = test_labels.to(device)  # 测试标签移入设备
    noisy_labels = noisy_labels.to(device)  # 高噪标签移入设备
    print(f"train wav={tuple(train_wav.shape)} spec={tuple(train_spec.shape)} tokens={tuple(train_tokens.shape)} classes={NUM_CLASSES}")  # 打印关键形状

    audio_enc = AudioEncoder(embed_dim=48).to(device)  # 音频编码器
    text_enc = TextEncoder(embed_dim=48).to(device)  # 文本编码器
    num_params = sum(p.numel() for p in audio_enc.parameters()) + sum(p.numel() for p in text_enc.parameters())  # 参数量
    print(f"params={num_params}")  # 打印参数量
    r1_init = eval_r1(audio_enc, text_enc, test_spec, test_labels)  # 随机初始化时的 R@1（下界对照）
    print(f"R@1 random_init={r1_init:.4f}")  # 打印随机初始化结果

    train_contrastive(audio_enc, text_enc, train_spec, train_tokens, train_labels)  # 训练对比模型
    r1_clean = eval_r1(audio_enc, text_enc, test_spec, test_labels)  # 干净测试 R@1
    r1_noisy = eval_r1(audio_enc, text_enc, noisy_spec, noisy_labels)  # 高噪测试 R@1
    print(f"R@1 clean={r1_clean:.4f} noisy={r1_noisy:.4f}")  # 打印检索结果

    frames = train_spec.permute(0, 2, 1).reshape(-1, train_spec.size(1))  # (N*T,bands) 所有训练帧
    mean = frames.mean(dim=0, keepdim=True)  # 特征均值
    std = frames.std(dim=0, keepdim=True) + 1e-5  # 特征标准差
    train_frames = (frames - mean) / std  # 标准化训练帧
    test_frames = (test_spec.permute(0, 2, 1).reshape(-1, test_spec.size(1)) - mean) / std  # 标准化测试帧
    cont = FeatureAutoencoder(train_spec.size(1), 8, discrete=False).to(device)  # 连续自编码器
    disc = FeatureAutoencoder(train_spec.size(1), 8, discrete=True, num_codes=64).to(device)  # 离散 VQ 自编码器
    train_autoencoder(cont, train_frames)  # 训练连续模型
    train_autoencoder(disc, train_frames)  # 训练离散模型
    cont.eval()  # 连续模型评估模式
    disc.eval()  # 离散模型评估模式
    with torch.no_grad():  # 评估不记录梯度
        cont_recon = cont(test_frames)[0]  # 连续重建
        cont_mse = F.mse_loss(cont_recon, test_frames).item()  # 连续重建 MSE
        disc_recon, _, usage, _ = disc(test_frames)  # 离散重建
        disc_mse = F.mse_loss(disc_recon, test_frames).item()  # 离散重建 MSE
        q_err = quantization_error(disc, test_frames)  # 隐变量到最近码字的误差
    print(f"quant continuous_mse={cont_mse:.4f} discrete_mse={disc_mse:.4f} quant_error={q_err:.4f} codebook_used={usage}/64")  # 打印连续/离散误差对比
    print(f"elapsed={time.perf_counter() - start:.2f}s")  # 打印耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
