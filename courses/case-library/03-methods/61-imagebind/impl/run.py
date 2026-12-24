"""Train a tiny ImageBind-style image/text/pseudo-audio shared embedding."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
from core import MiniImageBind, clip_loss  # 本目录模型和损失


def make_text_batch(prompts: list[str], device: torch.device):  # 字符级 prompt
    chars = sorted(set("".join(prompts)))  # 词表
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 留给 padding
    max_len = max(len(prompt) for prompt in prompts)  # 最长 prompt
    ids = torch.zeros((len(prompts), max_len), dtype=torch.long)  # 初始化
    mask = torch.zeros((len(prompts), max_len), dtype=torch.float32)  # 有效位
    for row, prompt in enumerate(prompts):  # 逐条编码
        token_ids = [stoi[ch] for ch in prompt]  # 字符 id
        ids[row, : len(token_ids)] = torch.tensor(token_ids)  # 填入
        mask[row, : len(token_ids)] = 1.0  # 有效标记
    return ids.to(device), mask.to(device), len(chars) + 1  # 返回


def retrieval_metrics(model: MiniImageBind, images: torch.Tensor, labels: torch.Tensor, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor, audio_proto: torch.Tensor, device: torch.device):  # 评测多种检索方向
    model.eval()  # 评估模式
    with torch.no_grad():  # 不记录梯度
        emb_list = []  # 图像 embedding 列表
        for start in range(0, images.size(0), 128):  # 分批
            emb_list.append(model.encode_image(images[start : start + 128].to(device)))  # 编码
        image_emb = torch.cat(emb_list, dim=0)  # (N,D)
        text_emb = model.encode_text(prompt_ids, prompt_mask)  # (10,D)
        audio_emb = model.encode_audio(audio_proto.to(device))  # (10,D)
        labels_dev = labels.to(device)  # 标签
        image_text = image_emb @ text_emb.T  # (N,10)
        image_audio = image_emb @ audio_emb.T  # (N,10)
        text_audio = text_emb @ audio_emb.T  # (10,10)
        i2t = (image_text.argmax(dim=1) == labels_dev).float().mean().item()  # image→text
        i2a = (image_audio.argmax(dim=1) == labels_dev).float().mean().item()  # image→audio
        t2a = (text_audio.argmax(dim=1) == torch.arange(10, device=device)).float().mean().item()  # text→audio
        a2t = (text_audio.argmax(dim=0) == torch.arange(10, device=device)).float().mean().item()  # audio→text
        t2i = (labels_dev[image_text.argmax(dim=0)] == torch.arange(10, device=device)).float().mean().item()  # text→image
        a2i = (labels_dev[image_audio.argmax(dim=0)] == torch.arange(10, device=device)).float().mean().item()  # audio→image
    return {"i2t": i2t, "i2a": i2a, "t2a": t2a, "a2t": a2t, "t2i": t2i, "a2i": a2i}  # 返回指标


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
    classes = payload["classes"]  # 类名
    mean = train_images.mean(dim=(0, 2, 3), keepdim=True)  # 均值
    std = train_images.std(dim=(0, 2, 3), keepdim=True) + 1e-6  # 标准差
    train_images = (train_images - mean) / std  # 标准化
    test_images = (test_images - mean) / std  # 标准化

    torch.manual_seed(2024)  # 伪音频的固定随机种子
    audio_dim = 32  # 伪音频向量维度
    audio_proto = torch.randn(10, audio_dim)  # 每类一个“音频原型”
    train_audio = audio_proto[train_labels] + 0.15 * torch.randn(train_labels.size(0), audio_dim)  # 训练音频
    test_audio = audio_proto[test_labels] + 0.15 * torch.randn(test_labels.size(0), audio_dim)  # 测试音频
    class_indices = [torch.nonzero(train_labels == c, as_tuple=False).squeeze(1) for c in range(10)]  # 每类训练下标

    prompts = [f"a photo of a {name}" for name in classes]  # 文本 prompt
    prompt_ids, prompt_mask, vocab_size = make_text_batch(prompts, device)  # token 化
    model = MiniImageBind(vocab_size, audio_dim=audio_dim, d_model=64).to(device)  # 三模态模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    initial = retrieval_metrics(model, test_images, test_labels, prompt_ids, prompt_mask, audio_proto, device)  # 初始检索
    print(f"device={device} params={sum(p.numel() for p in model.parameters()):,} audio_dim={audio_dim}")  # 模型信息
    print("initial=" + " ".join(f"{k}={v:.4f}" for k, v in initial.items()))  # 初始指标

    steps = 600  # 训练步数
    started = time.perf_counter()  # 计时
    for step in range(1, steps + 1):  # 训练循环
        model.train()  # 训练模式
        chosen = torch.cat([class_indices[c][torch.randint(len(class_indices[c]), (1,))] for c in range(10)])  # 每类一张
        images = train_images[chosen].to(device)  # (10,3,32,32)
        audio = train_audio[chosen].to(device)  # (10,32)
        image_emb = model.encode_image(images)  # 图像 embedding
        text_emb = model.encode_text(prompt_ids, prompt_mask)  # 文本 embedding
        audio_emb = model.encode_audio(audio)  # 音频 embedding
        loss_text = clip_loss(image_emb, text_emb, model.logit_scale)  # 图像-文本对齐
        loss_audio = clip_loss(image_emb, audio_emb, model.logit_scale)  # 图像-音频对齐
        loss = loss_text + loss_audio  # 只使用两种配对监督
        optimizer.zero_grad(set_to_none=True)  # 清空梯度
        loss.backward()  # 反向
        optimizer.step()  # 更新
        if step % 100 == 0:  # 打印
            print(f"step={step:03d} loss={loss.item():.4f} text={loss_text.item():.4f} audio={loss_audio.item():.4f}")  # 损失
    elapsed = time.perf_counter() - started  # 耗时
    final = retrieval_metrics(model, test_images, test_labels, prompt_ids, prompt_mask, audio_proto, device)  # 最终检索
    print("final=" + " ".join(f"{k}={v:.4f}" for k, v in final.items()) + f" elapsed={elapsed:.2f}s")  # 总结
    print(f"test_audio_shape={tuple(test_audio.shape)} logit_scale={model.logit_scale.exp().item():.3f}")  # 形状和温度


if __name__ == "__main__":  # 直接执行
    main()  # 开始
