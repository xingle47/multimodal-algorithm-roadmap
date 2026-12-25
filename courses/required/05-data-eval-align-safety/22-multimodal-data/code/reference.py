# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""合成图文清洗流水线：尺寸/长宽比/长度/伪 CLIP/近似重复 + InfoNCE 小对照。"""
from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch，用于张量计算
import torch.nn.functional as F  # 导入函数式接口，做归一化与余弦


def make_class_centers(num_classes: int, dim: int, seed: int) -> torch.Tensor:  # 生成合成语义类别中心
    """返回 num_classes 个单位向量，作为合成图文语义中心。"""
    generator = torch.Generator().manual_seed(seed)  # 独立生成器保证可复现
    centers = torch.randn(num_classes, dim, generator=generator)  # 高斯随机类别中心
    return F.normalize(centers, dim=-1)  # 归一化，便于用余弦分数


def make_synthetic_pairs(centers: torch.Tensor, n_unique: int, n_duplicates: int, seed: int, noise_scale: float = 0.12) -> dict[str, torch.Tensor]:  # 生成合成图文对
    """生成含尺寸/长宽比/长度/失配 caption 噪声和近似重复的合成对。"""
    num_classes, dim = centers.shape  # 读取类别数与特征维度
    generator = torch.Generator().manual_seed(seed)  # 本函数独立随机源
    labels = torch.randint(0, num_classes, (n_unique,), generator=generator)  # 每个样本的语义类别
    signal = F.normalize(torch.randn(n_unique, dim, generator=generator), dim=-1)  # 每对独有的内容信号
    image = 0.5 * centers[labels] + signal + noise_scale * torch.randn(n_unique, dim, generator=generator)  # 图像特征
    text = 0.5 * centers[labels] + signal + noise_scale * torch.randn(n_unique, dim, generator=generator)  # 对齐的文本特征
    width = torch.randint(128, 385, (n_unique,), generator=generator)  # 合成图像宽度
    height = torch.randint(128, 385, (n_unique,), generator=generator)  # 合成图像高度
    caption_len = torch.randint(20, 100, (n_unique,), generator=generator)  # 合成 caption 长度
    order = torch.randperm(n_unique, generator=generator)  # 用于走划分噪声子集的随机排列
    cursor = 0  # 排列切片游标
    size_idx = order[cursor:cursor + n_unique * 6 // 100]  # 6% 尺寸过小样本
    cursor += n_unique * 6 // 100  # 推进游标
    aspect_idx = order[cursor:cursor + n_unique * 6 // 100]  # 6% 极端长宽比样本
    cursor += n_unique * 6 // 100  # 推进游标
    short_idx = order[cursor:cursor + n_unique * 4 // 100]  # 4% 过短 caption
    cursor += n_unique * 4 // 100  # 推进游标
    long_idx = order[cursor:cursor + n_unique * 4 // 100]  # 4% 过长 caption
    cursor += n_unique * 4 // 100  # 推进游标
    mismatch_idx = order[cursor:cursor + n_unique * 35 // 100]  # 35% 图文类别失配
    width[size_idx] = 32  # 强制尺寸过滤失败
    width[aspect_idx] = 480  # 极端宽图
    height[aspect_idx] = 64  # 极端矮图
    caption_len[short_idx] = 2  # 强制长度下界失败
    caption_len[long_idx] = 160  # 强制长度上界失败
    partner = (torch.randperm(n_unique, generator=generator)[:mismatch_idx.numel()] + 1) % n_unique  # 换用另一对的内容信号
    text[mismatch_idx] = 0.5 * centers[labels[partner]] + signal[partner] + noise_scale * torch.randn(mismatch_idx.numel(), dim, generator=generator)  # 失配 caption
    if n_duplicates > 0:  # 有重复样本需求时
        duplicate_idx = torch.randperm(n_unique, generator=generator)[:n_duplicates]  # 选哪些样本复制
        dup_image = image[duplicate_idx] + 1e-4 * torch.randn(n_duplicates, dim, generator=generator)  # 近似重复图像
        dup_text = text[duplicate_idx] + 1e-4 * torch.randn(n_duplicates, dim, generator=generator)  # 近似重复文本
        image = torch.cat([image, dup_image], dim=0)  # 拼接图像特征
        text = torch.cat([text, dup_text], dim=0)  # 拼接文本特征
        width = torch.cat([width, width[duplicate_idx]], dim=0)  # 拼接宽度
        height = torch.cat([height, height[duplicate_idx]], dim=0)  # 拼接高度
        caption_len = torch.cat([caption_len, caption_len[duplicate_idx]], dim=0)  # 拼接长度
        labels = torch.cat([labels, labels[duplicate_idx]], dim=0)  # 拼接类别便于检查
    return {"image": image, "text": text, "width": width, "height": height, "caption_len": caption_len, "labels": labels}  # 返回合成数据


def pseudo_clip_score(image: torch.Tensor, text: torch.Tensor) -> torch.Tensor:  # 计算伪 CLIP 余弦分数
    """用归一化特征的余弦相似度替代真实 CLIP 分数。"""
    return F.cosine_similarity(image, text, dim=-1)  # 每个样本一个分数


def simhash(image: torch.Tensor) -> list[int]:  # 用特征符号位构造近似哈希
    """对每个样本的符号位打包成整数，作为近似重复桶键。"""
    bits = (image > 0).to(torch.int64)  # 符号位 0/1
    exponents = torch.arange(image.size(1), dtype=torch.int64)  # 位索引
    weights = torch.bitwise_left_shift(torch.ones_like(exponents), exponents)  # 2^i 位权
    hashes = (bits * weights).sum(dim=1)  # 打包成整数哈希
    return [int(value) for value in hashes.tolist()]  # 转为 Python 列表便于去重


def near_duplicate_mask(image: torch.Tensor, active: torch.Tensor) -> torch.Tensor:  # 在已保留样本内做近似去重
    """每个哈希桶只保留第一个仍活跃的样本。"""
    hashes = simhash(image)  # 每个样本的近似哈希
    seen: set[int] = set()  # 已出现的哈希桶
    keep = torch.zeros(image.size(0), dtype=torch.bool)  # 去重保留掩码
    for index, value in enumerate(hashes):  # 逐样本扫描
        if not bool(active[index]):  # 已在前序步骤被过滤
            continue  # 跳过
        if value in seen:  # 近似重复
            continue  # 丢弃重复项
        seen.add(value)  # 记录桶
        keep[index] = True  # 保留首个样本
    return keep  # 返回去重掩码


def filter_pipeline(image: torch.Tensor, text: torch.Tensor, width: torch.Tensor, height: torch.Tensor, caption_len: torch.Tensor, min_side: int = 64, max_aspect: float = 2.5, min_caption: int = 6, max_caption: int = 120, clip_threshold: float = 0.35) -> tuple[torch.Tensor, list[tuple[str, int, float]], torch.Tensor]:  # 五步清洗流水线
    """依次过滤尺寸、长宽比、caption 长度、伪 CLIP 分数、近似重复。"""
    n = image.size(0)  # 样本总数
    keep = torch.ones(n, dtype=torch.bool)  # 初始全部保留
    scores = pseudo_clip_score(image, text)  # 计算伪 CLIP 分数
    ratio = width.float() / height.float()  # 宽高比
    aspect = torch.maximum(ratio, 1.0 / ratio)  # 长边除短边
    masks = [  # 按顺序列出的过滤条件
        ("size", (width >= min_side) & (height >= min_side)),  # 尺寸下界
        ("aspect", aspect <= max_aspect),  # 长宽比上界
        ("caption", (caption_len >= min_caption) & (caption_len <= max_caption)),  # 长度范围
        ("clip", scores >= clip_threshold),  # 伪 CLIP 阈值
    ]  # 结束条件列表
    steps = []  # 记录每步保留数
    for name, mask in masks:  # 逐条件更新
        keep = keep & mask  # 累积保留
        steps.append((name, int(keep.sum().item()), float(keep.float().mean().item())))  # 记录保留数与比例
    dedup = near_duplicate_mask(image, keep)  # 仅对前序幸存样本去重
    keep = keep & dedup  # 并入去重结果
    steps.append(("dedup", int(keep.sum().item()), float(keep.float().mean().item())))  # 记录去重保留率
    return keep, steps, scores  # 返回最终掩码、每步统计与分数


class DualEncoder(torch.nn.Module):  # 双塔投影网络
    """把图像/文本特征投到同一单位球空间。"""
    def __init__(self, dim: int, hidden: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_net = torch.nn.Sequential(  # 图像投影塔
            torch.nn.Linear(dim, hidden),  # 升维
            torch.nn.GELU(),  # 非线性
            torch.nn.Linear(hidden, dim),  # 回到原维度
        )  # 结束图像塔
        self.text_net = torch.nn.Sequential(  # 文本投影塔
            torch.nn.Linear(dim, hidden),  # 升维
            torch.nn.GELU(),  # 非线性
            torch.nn.Linear(hidden, dim),  # 回到原维度
        )  # 结束文本塔

    def forward(self, image: torch.Tensor, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 前向传播
        image_emb = F.normalize(self.image_net(image), dim=-1)  # 图像单位向量
        text_emb = F.normalize(self.text_net(text), dim=-1)  # 文本单位向量
        return image_emb, text_emb  # 返回两路嵌入


def info_nce_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:  # 对称 InfoNCE
    """batch 内图文互为正样本，其余为负样本。"""
    logits = image_emb @ text_emb.t() / temperature  # (B,B) 相似度矩阵
    labels = torch.arange(logits.size(0), device=logits.device)  # 对角线正样本
    image_to_text = F.cross_entropy(logits, labels)  # 图找文
    text_to_image = F.cross_entropy(logits.t(), labels)  # 文找图
    return 0.5 * (image_to_text + text_to_image)  # 双向平均


def train_dual_encoder(image: torch.Tensor, text: torch.Tensor, dim: int, steps: int = 200, batch_size: int = 256, seed: int = 1, lr: float = 1e-3) -> tuple[DualEncoder, list[float]]:  # 训练小双塔
    """固定初始化与步数，返回模型和 loss 轨迹。"""
    torch.manual_seed(seed)  # 固定模型初始化
    model = DualEncoder(dim)  # 小双塔
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam
    generator = torch.Generator().manual_seed(seed)  # 固定 batch 采样
    losses = []  # 记录训练损失
    for step in range(steps):  # 固定步数训练
        index = torch.randint(0, image.size(0), (batch_size,), generator=generator)  # 抽 batch
        image_emb, text_emb = model(image[index], text[index])  # 两路嵌入
        loss = info_nce_loss(image_emb, text_emb)  # 对比损失
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新
        losses.append(float(loss.item()))  # 记录
    return model, losses  # 返回模型与轨迹


def make_eval_pairs(centers: torch.Tensor, n: int, seed: int, noise_scale: float = 0.12) -> tuple[torch.Tensor, torch.Tensor]:  # 生成干净评测集
    """生成与训练同类别中心、带独立内容信号且无失配的图文对。"""
    num_classes, dim = centers.shape  # 类别与维度
    generator = torch.Generator().manual_seed(seed)  # 独立随机源
    labels = torch.randint(0, num_classes, (n,), generator=generator)  # 评测类别
    signal = F.normalize(torch.randn(n, dim, generator=generator), dim=-1)  # 每对独有的内容信号
    image = 0.5 * centers[labels] + signal + noise_scale * torch.randn(n, dim, generator=generator)  # 图像特征
    text = 0.5 * centers[labels] + signal + noise_scale * torch.randn(n, dim, generator=generator)  # 文本特征
    return image, text  # 返回评测对


def retrieval_r1(model: DualEncoder, image: torch.Tensor, text: torch.Tensor) -> tuple[float, float]:  # 计算图文检索指标
    """返回图找文 R@1 与平均排名。"""
    model.eval()  # 评估模式
    with torch.no_grad():  # 不记录梯度
        image_emb, text_emb = model(image, text)  # 单位嵌入
        similarity = image_emb @ text_emb.t()  # (N,N) 相似度
        ranks = similarity.argsort(dim=1, descending=True)  # 每行降序索引
        targets = torch.arange(image.size(0))  # 对角正样本位置
        first = (ranks[:, 0] == targets).float().mean().item()  # R@1
        positions = (ranks == targets[:, None]).nonzero(as_tuple=False)[:, 1]  # 正样本排名下标
        mean_rank = positions.float().mean().item() + 1.0  # 平均排名从 1 开始
    return float(first), float(mean_rank)  # 返回两项
