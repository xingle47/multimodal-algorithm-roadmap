"""Train shared-projector image/video classification on CIFAR-10."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import MiniVideoLLaVA  # 本目录模型


def make_video(images: torch.Tensor) -> torch.Tensor:  # 生成 4 帧伪视频
    shifts = [(0, 0), (1, 0), (-1, 0), (0, 1)]  # 每帧位移
    return torch.stack([torch.roll(images, shifts=shift, dims=(2, 3)) for shift in shifts], dim=1)  # (N,4,3,32,32)


@torch.no_grad()  # 评估不记录梯度
def evaluate(model: MiniVideoLLaVA, images: torch.Tensor, videos: torch.Tensor, labels: torch.Tensor, device: torch.device):  # 图像/视频准确率
    model.eval()  # 评估模式
    img_correct = vid_correct = total = 0  # 计数
    for start in range(0, images.size(0), 128):  # 分批
        imgs = images[start : start + 128].to(device)  # 图像
        vids = videos[start : start + 128].to(device)  # 视频帧
        labs = labels[start : start + 128].to(device)  # 标签
        img_logits, _, _ = model.forward_image(imgs)  # 图像分支
        vid_logits, _, _ = model.forward_video(vids)  # 视频分支
        img_correct += (img_logits.argmax(dim=1) == labs).sum().item()  # 图像命中
        vid_correct += (vid_logits.argmax(dim=1) == labs).sum().item()  # 视频命中
        total += labs.size(0)  # 样本数
    return img_correct / total, vid_correct / total  # 两个准确率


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
    train_videos = make_video(train_images)  # 训练伪视频
    test_videos = make_video(test_images)  # 测试伪视频
    train_loader = DataLoader(TensorDataset(train_images, train_videos, train_labels), batch_size=64, shuffle=True, num_workers=0)  # 训练

    model = MiniVideoLLaVA(d_model=64, n_frames=4).to(device)  # 模型
    params = sum(p.numel() for p in model.parameters())  # 参数量
    with torch.no_grad():  # 形状检查
        imgs = train_images[:2].to(device)  # 图像
        vids = train_videos[:2].to(device)  # 视频
        img_logits, img_tokens, img_proj = model.forward_image(imgs)  # 图像分支
        vid_logits, vid_tokens, vid_proj = model.forward_video(vids)  # 视频分支
        print(f"device={device} params={params:,} img_tokens={tuple(img_tokens.shape)} vid_tokens={tuple(vid_tokens.shape)} img_proj={tuple(img_proj.shape)} vid_proj={tuple(vid_proj.shape)} img_logits={tuple(img_logits.shape)} vid_logits={tuple(vid_logits.shape)}")  # 输出 shape

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    started = time.perf_counter()  # 计时
    for epoch in range(1, 9):  # 8 个 epoch
        model.train()  # 训练模式
        running_loss = 0.0  # 累计损失
        seen = 0  # 样本数
        for images, videos, labels in train_loader:  # 遍历 batch
            images = images.to(device)  # 上设备
            videos = videos.to(device)  # 上设备
            labels = labels.to(device)  # 上设备
            img_logits, _, _ = model.forward_image(images)  # 图像分支
            vid_logits, _, _ = model.forward_video(videos)  # 视频分支
            loss = F.cross_entropy(img_logits, labels) + F.cross_entropy(vid_logits, labels)  # 双分支联合损失
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            optimizer.step()  # 更新
            running_loss += loss.item() * images.size(0)  # 累计
            seen += images.size(0)  # 样本数
        img_acc, vid_acc = evaluate(model, test_images, test_videos, test_labels, device)  # 测试
        print(f"epoch={epoch:02d} loss={running_loss/seen:.4f} image_acc={img_acc:.4f} video_acc={vid_acc:.4f}")  # 输出
    elapsed = time.perf_counter() - started  # 耗时
    print(f"RESULT image_acc={img_acc:.4f} video_acc={vid_acc:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
