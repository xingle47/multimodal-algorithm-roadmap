"""Compare SigLIP sigmoid loss and CLIP softmax loss on CIFAR-10 prompts."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
from core import MiniCLIP, SigmoidLoss, SoftmaxLoss  # 本目录模型和损失


def make_text_batch(prompts: list[str], device: torch.device):  # 字符级 prompt -> ids、mask、词表大小
    chars = sorted(set("".join(prompts)))  # 词表
    stoi = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 留给 padding
    max_len = max(len(prompt) for prompt in prompts)  # 最长 prompt
    ids = torch.zeros((len(prompts), max_len), dtype=torch.long)  # 初始化
    mask = torch.zeros((len(prompts), max_len), dtype=torch.float32)  # 有效位
    for row, prompt in enumerate(prompts):  # 逐条编码
        token_ids = [stoi[ch] for ch in prompt]  # 字符 id
        ids[row, : len(token_ids)] = torch.tensor(token_ids)  # 填入
        mask[row, : len(token_ids)] = 1.0  # 标记有效
    return ids.to(device), mask.to(device), len(chars) + 1  # 返回


def get_prompt_batch(prompt_ids, prompt_mask, classes):  # 取当前批的 prompt
    return prompt_ids[classes], prompt_mask[classes]  # 返回 ids 和 mask


def eval_retrieval(model: MiniCLIP, images: torch.Tensor, labels: torch.Tensor, prompt_ids: torch.Tensor, prompt_mask: torch.Tensor, device: torch.device):  # 计算双向 R@1
    model.eval()  # 评估模式
    with torch.no_grad():  # 不记录梯度
        image_emb_list = []  # 保存图像 embedding
        for start in range(0, images.size(0), 128):  # 分批编码
            batch = images[start : start + 128].to(device)  # 当前批
            image_emb_list.append(model.encode_image(batch))  # 编码
        image_emb = torch.cat(image_emb_list, dim=0)  # (N,D)
        text_emb = model.encode_text(prompt_ids, prompt_mask)  # (10,D)
        sim = image_emb @ text_emb.T  # (N,10)
        labels_dev = labels.to(device)  # 标签上设备
        i2t = (sim.argmax(dim=1) == labels_dev).float().mean().item()  # image→text R@1
        text_to_image = labels_dev[sim.argmax(dim=0)]  # 每个文本检索到的图像标签
        t2i = (text_to_image == torch.arange(10, device=device)).float().mean().item()  # text→image R@1
    return i2t, t2i  # 两个方向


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
    class_indices = [torch.nonzero(train_labels == c, as_tuple=False).squeeze(1) for c in range(10)]  # 每类训练图下标

    prompts = [f"a photo of a {name}" for name in classes]  # 10 条类 prompt
    prompt_ids, prompt_mask, vocab_size = make_text_batch(prompts, device)  # 文本 token

    for loss_name in ("sigmoid", "softmax"):  # 两种损失
        for batch_size in (4, 10):  # 两种训练 batch
            torch.manual_seed(1337)  # 每次配置同样种子
            model = MiniCLIP(vocab_size, d_model=64).to(device)  # 建模
            loss_fn = (SigmoidLoss() if loss_name == "sigmoid" else SoftmaxLoss()).to(device)  # 损失函数
            optimizer = torch.optim.AdamW(  # 优化两个部分的参数
                list(model.parameters()) + list(loss_fn.parameters()), lr=2e-3, weight_decay=1e-4  # 编码器 + loss 参数
            )  # 结束优化器
            before = eval_retrieval(model, test_images, test_labels, prompt_ids, prompt_mask, device)  # 初始检索
            started = time.perf_counter()  # 计时
            for step in range(1, 501):  # 500 steps
                model.train()  # 训练模式
                chosen_classes = torch.randperm(10)[:batch_size]  # 当前 batch 的类别
                chosen_indices = torch.cat([class_indices[c][torch.randint(len(class_indices[c]), (1,))] for c in chosen_classes])  # 每类取一张
                images = train_images[chosen_indices].to(device)  # (B,3,32,32)
                ids, mask = get_prompt_batch(prompt_ids, prompt_mask, chosen_classes)  # 对应 prompt
                image_emb, text_emb = model(images, ids, mask)  # 两种 embedding
                loss = loss_fn(image_emb, text_emb)  # 选择 sigmoid/softmax
                optimizer.zero_grad(set_to_none=True)  # 清空梯度
                loss.backward()  # 反向
                optimizer.step()  # 更新
                if step % 100 == 0:  # 周期性打印
                    print(f"config={loss_name} batch={batch_size} step={step} loss={loss.item():.4f}")  # 收敛轨迹
            elapsed = time.perf_counter() - started  # 耗时
            after = eval_retrieval(model, test_images, test_labels, prompt_ids, prompt_mask, device)  # 最终检索
            print(f"RESULT loss={loss_name} batch={batch_size} before_i2t={before[0]:.4f} before_t2i={before[1]:.4f} i2t={after[0]:.4f} t2i={after[1]:.4f} elapsed={elapsed:.2f}s")  # 结果


if __name__ == "__main__":  # 直接执行
    main()  # 开始
