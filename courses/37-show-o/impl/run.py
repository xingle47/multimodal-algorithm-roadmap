"""Train Show-o dual-head miniature: text AR loss + image masked-token loss."""

from __future__ import annotations  # 延迟类型注解求值
from pathlib import Path  # 路径定位
import time  # 计时
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 交叉熵
from torch.utils.data import DataLoader, TensorDataset  # 数据加载

from core import ShowODualHead  # 本目录模型


PAD = 0  # pad token
BOS = 1  # text 起始 token
EOS = 2  # text 结束 token
MASK = 3  # 被 mask 的图像 token 在共享词表中的 id


def build_text_tables(classes: list[str]):  # 建立词级 char vocab 和每个类别的文本输入/目标
    chars = sorted(set("".join(classes)))  # 字符词表
    stoi = {ch: 4 + i for i, ch in enumerate(chars)}  # 4 以前留给特殊 token
    text_vocab = 4 + len(chars)  # 文本词表大小
    max_chars = max(len(name) for name in classes)  # 最长类名
    text_len = max_chars + 1  # +1 给 BOS/EOS 平移
    ins, tgts = [], []  # 每个类的文本输入和目标
    for name in classes:  # 遍历类名
        ids = [stoi[ch] for ch in name]  # 字符 id
        ins.append([BOS] + ids + [PAD] * (text_len - len(ids) - 1))  # BOS + chars + pad
        tgts.append(ids + [EOS] + [PAD] * (text_len - len(ids) - 1))  # chars + EOS + pad
    return torch.tensor(ins), torch.tensor(tgts), text_vocab, text_len  # 返回


def image_color_tokens(images: torch.Tensor) -> torch.Tensor:  # 4x4 patch 平均 RGB 量化成 64 种颜色 token
    patches = images.unfold(2, 4, 4).unfold(3, 4, 4)  # (N,3,8,8,4,4)
    mean_rgb = patches.mean(dim=(4, 5))  # (N,3,8,8)
    q = (mean_rgb * 4).long().clamp(0, 3)  # 每通道 2 bit
    codes = q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2]  # 64 种颜色 code
    return codes.flatten(1)  # (N,64) 值 0..63


@torch.no_grad()  # 评估不记录梯度
def evaluate(model: ShowODualHead, img_ids: torch.Tensor, text_in: torch.Tensor, text_target: torch.Tensor, codes: torch.Tensor, text_vocab: int, text_len: int, device: torch.device):  # 文本 token / 图像 token 准确率
    model.eval()  # 评估模式
    text_ok = text_cnt = img_ok = img_cnt = 0  # 计数器
    N = img_ids.size(0)  # 样本数
    img_mask_eval = torch.zeros((N, 64), dtype=torch.bool, device=device)  # 固定 mask
    img_mask_eval[:, 0::2] = True  # 每两个 patch mask 一个
    for start in range(0, N, 128):  # 分批
        imgs = img_ids[start : start + 128].to(device)  # 图像 token
        tin = text_in[start : start + 128].to(device)  # 文本输入
        ttar = text_target[start : start + 128].to(device)  # 文本目标
        codes_b = codes[start : start + 128].to(device)  # 真实颜色 code
        mask_b = img_mask_eval[start : start + 128]  # 对应 mask
        B = imgs.size(0)  # batch
        seq_u = torch.cat([imgs, tin], dim=1)  # understanding: 图像 + 文本
        mask_u = torch.cat([torch.ones((B, 64), dtype=torch.bool, device=device), torch.zeros((B, text_len), dtype=torch.bool, device=device)], dim=1)  # 图像标记
        text_logits, _ = model(seq_u, mask_u)  # 前向
        text_logits = text_logits[:, -text_len:, :]  # 只取文本位置
        valid = ttar.ne(0)  # 忽略 PAD 目标
        text_ok += (text_logits.argmax(dim=-1)[valid] == ttar[valid]).sum().item()  # token 正确数
        text_cnt += valid.sum().item()  # token 总数
        masked = torch.where(mask_b, torch.full_like(imgs, MASK), imgs)  # 输入中的 mask
        seq_g = torch.cat([tin, masked], dim=1)  # generation: 文本 + masked 图像
        mask_g = torch.cat([torch.zeros((B, text_len), dtype=torch.bool, device=device), torch.ones((B, 64), dtype=torch.bool, device=device)], dim=1)  # 图像标记
        _, image_logits = model(seq_g, mask_g)  # 前向
        image_logits = image_logits[:, -64:, :]  # 只取图像位置
        img_ok += (image_logits.argmax(dim=-1)[mask_b] == codes_b[mask_b]).sum().item()  # 图像 token 正确数
        img_cnt += mask_b.sum().item()  # 图像 token 总数
    return text_ok / text_cnt, img_ok / img_cnt  # 两种准确率


def main() -> None:  # 主实验
    torch.manual_seed(1337)  # 固定种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 设备
    root = Path(__file__).resolve().parents[3]  # 仓库根目录
    data_path = root / "data" / "cifar10_tiny.pt"  # 数据
    if not data_path.exists():  # 检查
        raise FileNotFoundError("请先运行 python scripts/prepare_datasets.py")  # 提示
    payload = torch.load(data_path, weights_only=True)  # 读取
    train_images = payload["train_images"].float() / 255.0  # 0-1 图像
    test_images = payload["test_images"].float() / 255.0  # 测试图像
    train_labels = payload["train_labels"]  # 标签
    test_labels = payload["test_labels"]  # 测试标签
    classes = payload["classes"]  # 类名
    text_tables, target_tables, text_vocab, text_len = build_text_tables(classes)  # 文本词表和表
    train_text_in = text_tables[train_labels]  # (N,text_len)
    train_text_target = target_tables[train_labels]  # (N,text_len)
    test_text_in = text_tables[test_labels]  # 测试
    test_text_target = target_tables[test_labels]  # 测试
    train_codes = image_color_tokens(train_images)  # 图像色码
    test_codes = image_color_tokens(test_images)  # 测试色码
    image_offset = text_vocab  # 图像 token 在共享词表中的偏移
    train_img_ids = train_codes + image_offset  # 共享词表 id
    test_img_ids = test_codes + image_offset  # 测试 id

    train_loader = DataLoader(  # 训练数据
        TensorDataset(train_img_ids, train_text_in, train_text_target, train_codes),  # 4 个张量
        batch_size=64, shuffle=True, num_workers=0,  # batch
    )  # 结束 DataLoader
    model = ShowODualHead(text_vocab, image_vocab_size=64, d_model=64, n_heads=4, n_layers=2, max_len=80).to(device)  # 模型
    params = sum(p.numel() for p in model.parameters())  # 参数量
    print(f"device={device} params={params:,} text_vocab={text_vocab} text_len={text_len} image_vocab=64")  # 模型信息
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)  # 优化器
    global_step = 0  # 训练步
    started = time.perf_counter()  # 计时

    for epoch in range(1, 9):  # 8 个 epoch
        model.train()  # 训练模式
        running_text = running_image = 0.0  # 累计损失
        seen = 0  # 样本数
        for img_ids, text_in, text_target, codes in train_loader:  # 遍历 batch
            img_ids = img_ids.to(device)  # 图像 id
            text_in = text_in.to(device)  # 文本输入
            text_target = text_target.to(device)  # 文本目标
            codes = codes.to(device)  # 图像色码目标
            B = img_ids.size(0)  # batch
            mask = torch.rand((B, 64), device=device) < 0.5  # 随机 mask 50% 图像 token
            mask[:, 0] = True  # 至少 mask 一个
            seq_u = torch.cat([img_ids, text_in], dim=1)  # 理解：图像 + 文本
            mask_u = torch.cat([torch.ones((B, 64), dtype=torch.bool, device=device), torch.zeros((B, text_len), dtype=torch.bool, device=device)], dim=1)  # 图像标记
            text_logits, _ = model(seq_u, mask_u)  # 前向
            text_logits = text_logits[:, -text_len:, :]  # 文本位置 logits
            text_loss = F.cross_entropy(text_logits.reshape(-1, text_vocab), text_target.reshape(-1), ignore_index=PAD)  # 文本 AR loss
            masked_img = torch.where(mask, torch.full_like(img_ids, MASK), img_ids)  # 被 mask 图像 token
            seq_g = torch.cat([text_in, masked_img], dim=1)  # 生成：文本 + masked 图像
            mask_g = torch.cat([torch.zeros((B, text_len), dtype=torch.bool, device=device), torch.ones((B, 64), dtype=torch.bool, device=device)], dim=1)  # 图像标记
            _, image_logits = model(seq_g, mask_g)  # 前向
            image_logits = image_logits[:, -64:, :]  # 图像位置 logits
            image_loss = F.cross_entropy(image_logits[mask], codes[mask])  # 图像扩散/重构 loss
            if global_step == 0:  # 首次 step 做分头梯度检查
                g_text = torch.autograd.grad(text_loss, model.token_embedding.weight, retain_graph=True)[0].norm().item()  # 文本梯度
                g_image = torch.autograd.grad(image_loss, model.token_embedding.weight, retain_graph=True)[0].norm().item()  # 图像梯度
                print(f"grad_check step=0 text_grad_norm={g_text:.6f} image_grad_norm={g_image:.6f}")  # 输出
            loss = text_loss + image_loss  # 两路损失相加
            optimizer.zero_grad(set_to_none=True)  # 清空梯度
            loss.backward()  # 反向
            optimizer.step()  # 更新
            running_text += text_loss.item() * B  # 累计文本
            running_image += image_loss.item() * B  # 累计图像
            seen += B  # 样本计数
            global_step += 1  # 步数
        text_acc, image_acc = evaluate(model, test_img_ids, test_text_in, test_text_target, test_codes, text_vocab, text_len, device)  # 评估
        print(f"epoch={epoch:02d} text_loss={running_text/seen:.4f} image_loss={running_image/seen:.4f} text_acc={text_acc:.4f} image_acc={image_acc:.4f}")  # 输出

    final_text_acc, final_image_acc = evaluate(model, test_img_ids, test_text_in, test_text_target, test_codes, text_vocab, text_len, device)  # 最终评测
    elapsed = time.perf_counter() - started  # 耗时
    print(f"RESULT text_acc={final_text_acc:.4f} image_acc={final_image_acc:.4f} elapsed={elapsed:.2f}s")  # 总结


if __name__ == "__main__":  # 直接执行
    main()  # 开始
