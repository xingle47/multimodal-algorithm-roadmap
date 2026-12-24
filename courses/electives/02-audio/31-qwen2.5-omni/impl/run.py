"""Validate TMRoPE time alignment and train a tiny omni-style classifier."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniQwen25Omni  # 本目录模型


def build_positions(text_len: int, n_frames: int = 4, grid: int = 4) -> torch.Tensor:  # 构造 (t,h,w) 位置序列
    rows = []  # 收集位置
    for i in range(text_len):  # 文本时间
        rows.append((i, 0, 0))  # (t, h=0, w=0)
    for f in range(n_frames):  # 音频/视频帧
        t = text_len + f  # 音视频共享时间轴，从文本之后开始
        rows.append((t, 0, 0))  # 该帧 audio token
        for h in range(grid):  # 视觉 patch 高
            for w in range(grid):  # 视觉 patch 宽
                rows.append((t, h, w))  # 同一帧的 16 个 patch
    return torch.tensor(rows, dtype=torch.long)  # (S,3)


def make_frames(images: torch.Tensor) -> torch.Tensor:  # 由 CIFAR 图像生成 4 个平移视频帧
    shifts = [(0, 0), (1, 0), (-1, 0), (0, 1)]  # 4 个伪视频帧位移
    return torch.stack([torch.roll(images, shifts=shift, dims=(2, 3)) for shift in shifts], dim=1)  # (N,4,3,32,32)


def make_pseudo_audio(frames: torch.Tensor) -> torch.Tensor:  # 从视频帧生成 16 维伪音频特征
    B, T, C, H, W = frames.shape  # 解包
    gray = frames.mean(dim=2)  # (B,T,H,W) 灰度帧
    pooled = F.adaptive_avg_pool2d(gray.reshape(B * T, 1, H, W), (4, 4))  # (B*T,1,4,4)
    return pooled.reshape(B, T, 16)  # (B,T,16)


@torch.no_grad()  # 评估不记录梯度
def evaluate(model: MiniQwen25Omni, frames: torch.Tensor, audio: torch.Tensor, labels: torch.Tensor, prompt_ids: torch.Tensor, positions: torch.Tensor, device: torch.device) -> float:  # 测试准确率
    model.eval()  # 评估模式
    correct = total = 0  # 计数
    for start in range(0, frames.size(0), 128):  # 分批
        fr = frames[start : start + 128].to(device)  # 视频帧
        au = audio[start : start + 128].to(device)  # 音频帧
        lab = labels[start : start + 128].to(device)  # 标签
        B = fr.size(0)  # batch
        p = prompt_ids.unsqueeze(0).expand(B, -1).to(device)  # prompt token
        pos = positions.unsqueeze(0).expand(B, -1, -1).to(device)  # 位置
        logits = model(fr, au, p, pos)  # 前向
        correct += (logits.argmax(dim=1) == lab).sum().item()  # 命中
        total += lab.size(0)  # 样本数
    return correct / total  # 准确率


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 数据
    if not data_path.exists():  # 检查
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 提示
    payload = torch.load(data_path, weights_only=True)  # 读取
    train_images = payload["train_images"].float() / 255.0  # 转浮点
    test_images = payload["test_images"].float() / 255.0  # 测试
    train_labels = payload["train_labels"]  # 标签
    test_labels = payload["test_labels"]  # 标签
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train_images = (train_images - mean) / std  # 标准化
    test_images = (test_images - mean) / std  # 标准化
    train_frames = make_frames(train_images)  # 训练伪视频
    test_frames = make_frames(test_images)  # 测试伪视频
    train_audio = make_pseudo_audio(train_frames)  # 训练伪音频（4x4 灰度池化）
    test_audio = make_pseudo_audio(test_frames)  # 测试伪音频

    prompt = "what is this?"  # 固定文本 prompt
    chars = sorted(set(prompt))  # 文本字符词表
    stoi = {ch: i for i, ch in enumerate(chars)}  # 字符 -> id
    prompt_ids = torch.tensor([stoi[ch] for ch in prompt], dtype=torch.long)  # (Lt,)
    Lt = prompt_ids.numel()  # 文本 token 数
    positions = build_positions(Lt, n_frames=4, grid=4)  # (S,3)
    n_frames = 4  # 帧数
    S = positions.size(0)  # 总序列长度
    t = positions[:, 0]  # 时间坐标
    monotonic = bool((t[1:] >= t[:-1]).all().item())  # 全局时间单调性
    audio_idx = [Lt + f * 17 for f in range(n_frames)]  # 每个帧 audio token 下标
    video_start = [idx + 1 for idx in audio_idx]  # 每个帧 video token 起始下标
    aligned = all(  # 音视频同帧时间对齐
        (positions[audio_idx[f], 0] == positions[video_start[f] : video_start[f] + 16, 0]).all().item()  # audio 与 16 个 video token
        for f in range(n_frames)  # 遍历帧
    )  # 结束对齐检查
    print(f"TMRoPE prompt_tokens={Lt} frames={n_frames} audio_tokens=4 video_tokens={4 * 16} seq_len={S}")  # 序列信息
    print(f"time_range=({int(t.min())},{int(t.max())}) time_values={int(t.unique().numel())} monotonic={monotonic} audio_video_aligned={aligned} patch_grid=4x4")  # 位置检查

    torch.manual_seed(1337)  # 重置模型初始化种子
    model = MiniQwen25Omni(text_vocab_size=len(chars), audio_dim=16, d_model=64, n_heads=4, n_frames=4, patch_size=8).to(device)  # 模型
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,} text_vocab={len(chars)} tmrope_axes=4t+2h+2w")  # 模型信息
    train_loader = DataLoader(TensorDataset(train_frames, train_audio, train_labels), batch_size=64, shuffle=True, num_workers=0)  # 训练
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    started = time.perf_counter()  # 计时

    for epoch in range(1, 9):  # 8 个 epoch
        model.train()  # 训练模式
        total_loss = 0.0  # 累计损失
        seen = 0  # 样本数
        for fr, au, lab in train_loader:  # 遍历 batch
            fr = fr.to(device)  # 视频帧
            au = au.to(device)  # 音频帧
            lab = lab.to(device)  # 标签
            B = fr.size(0)  # batch
            p = prompt_ids.unsqueeze(0).expand(B, -1).to(device)  # prompt
            pos = positions.unsqueeze(0).expand(B, -1, -1).to(device)  # 位置
            logits = model(fr, au, p, pos)  # 前向
            loss = F.cross_entropy(logits, lab)  # 分类损失
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            optimizer.step()  # 更新
            total_loss += loss.item() * B  # 累计
            seen += B  # 样本数
        acc = evaluate(model, test_frames, test_audio, test_labels, prompt_ids, positions, device)  # 测试
        print(f"epoch={epoch:02d} train_loss={total_loss/seen:.4f} test_acc={acc:.4f}")  # 输出
    elapsed = time.perf_counter() - started  # 耗时
    print(f"RESULT monotonic={monotonic} aligned={aligned} test_acc={acc:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
