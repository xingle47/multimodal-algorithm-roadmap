"""Train a tiny multilingual image-text retriever on synthetic concepts.

Run from the repository root with:
    .venv/Scripts/python courses/electives/08-domain/51-domain-multilingual/impl/run.py

The experiment compares an English-only training mixture, a balanced
multilingual mixture, and an English-heavy mixture.  All images and captions
are synthetic; no pretrained weights, downloads, or external datasets are used.
"""

from __future__ import annotations  # 允许使用延迟求值的类型注解
import time  # 记录整个实验的运行时间
import torch  # 导入 PyTorch
from core import TEMPERATURE, TinyMultilingualVLM, build_vocab, encode_tokens, retrieval_accuracy, symmetric_info_nce, tokenize_caption  # 从同目录的 core.py 导入模型与指标

LANGUAGES = ("en", "es", "zh")  # 三种语言；顺序决定后面语言概率的排列
COLORS = (  # 颜色定义：(英文名, 西班牙文名, 中文名, RGB)
    ("red", "rojo", "红色", (0.85, 0.20, 0.20)),  # 红色
    ("green", "verde", "绿色", (0.20, 0.75, 0.25)),  # 绿色
    ("blue", "azul", "蓝色", (0.20, 0.40, 0.85)),  # 蓝色
    ("yellow", "amarillo", "黄色", (0.90, 0.85, 0.20)),  # 黄色
    ("purple", "morado", "紫色", (0.60, 0.30, 0.75)),  # 紫色
    ("orange", "naranja", "橙色", (0.95, 0.50, 0.15)),  # 橙色
)  # 结束颜色定义
SHAPES = (  # 形状定义：(英文名, 西班牙文名, 中文名)；西班牙文都选阳性名词
    ("circle", "círculo", "圆形"),  # 圆形
    ("square", "cuadrado", "正方形"),  # 正方形
    ("triangle", "triángulo", "三角形"),  # 三角形
    ("diamond", "rombo", "菱形"),  # 菱形
    ("oval", "óvalo", "椭圆"),  # 椭圆
)  # 结束形状定义
CONCEPTS = [(color, shape) for color in COLORS for shape in SHAPES]  # 6 色 × 5 形状 = 30 个视觉概念
NUM_CONCEPTS = len(CONCEPTS)  # 概念数量，也是每个检索候选项的数量
SEED = 1337  # 模型初始化和全局随机种子
STEPS = 300  # 每个条件训练 300 步
TRAIN_PER_CONCEPT = 20  # 每个概念生成 20 张不同的训练图
TEST_GROUPS = {"en": 4, "es": 3, "zh": 2}  # 每种语言使用多少个测试组，模拟测试集规模不均
MAX_TEST_GROUPS = max(TEST_GROUPS.values())  # 需要生成的最大测试组数


def caption_text(lang: str, color: tuple, shape: tuple) -> str:  # 按语言模板生成图注
    if lang == "en":  # 英文词序：冠词 + 颜色 + 形状
        return f"a {color[0]} {shape[0]}"  # 例如 "a red circle"
    if lang == "es":  # 西班牙文词序与英文不同：冠词 + 形状 + 颜色
        return f"un {shape[1]} {color[1]}"  # 例如 "un círculo rojo"；所有形状均为阳性
    return f"{color[2]}{shape[2]}"  # 中文直接拼接颜色和形状，例如 "红色圆形"


def render_image(color: tuple, shape: tuple, generator: torch.Generator) -> torch.Tensor:  # 渲染一张 16×16 的三通道合成图
    """Render one synthetic image: a colored shape on a dark background."""
    size = 16  # 固定分辨率；再大就会明显变慢，对 CPU 不友好
    axis = torch.linspace(-1.0, 1.0, size)  # 一维归一化坐标，范围 [-1, 1]
    grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")  # 两个 (16, 16) 坐标网格
    r = torch.rand(4, generator=generator)  # 一次采样：尺度、中心 x、中心 y、椭圆方向
    scale = 0.55 + 0.25 * r[0]  # 形状尺寸在 0.55 到 0.80 之间随机
    margin = 1.0 - 0.5 * scale - 0.05  # 中心可移动范围，保证形状不贴边
    cx = (2.0 * r[1] - 1.0) * margin  # 随机中心横坐标
    cy = (2.0 * r[2] - 1.0) * margin  # 随机中心纵坐标
    dx = grid_x - cx  # 每个像素到形状中心的横向偏移
    dy = grid_y - cy  # 每个像素到形状中心的纵向偏移
    if shape[0] == "circle":  # 圆形
        mask = dx * dx + dy * dy <= (0.5 * scale) ** 2  # 到中心的距离不超过半径
    elif shape[0] == "square":  # 正方形
        mask = (dx.abs() <= 0.5 * scale) & (dy.abs() <= 0.5 * scale)  # 横纵偏移都不超过半边长
    elif shape[0] == "triangle":  # 三角形（尖朝上）
        inside_y = (dy >= -0.5 * scale) & (dy <= 0.5 * scale)  # 先限定纵向范围
        half_width = (dy + 0.5 * scale) * 0.5  # 半宽从顶部的 0 线性增长到底部的 scale/2
        mask = inside_y & (dx.abs() <= half_width)  # 再限定横向范围
    elif shape[0] == "diamond":  # 菱形
        mask = dx.abs() + dy.abs() <= 0.5 * scale  # 曼哈顿距离不超过半对角线
    else:  # 剩下的形状是椭圆
        long_axis = 0.45 * scale  # 长半轴
        short_axis = 0.25 * scale  # 短半轴
        if r[3] > 0.5:  # 一半概率让椭圆竖直
            mask = (dx / short_axis) ** 2 + (dy / long_axis) ** 2 <= 1.0  # 竖直椭圆
        else:  # 另一半概率让椭圆水平
            mask = (dx / long_axis) ** 2 + (dy / short_axis) ** 2 <= 1.0  # 水平椭圆
    background = torch.full((3, size, size), 0.12)  # 深灰色背景，避免形状颜色被背景干扰
    rgb = torch.tensor(color[3], dtype=torch.float32).view(3, 1, 1)  # RGB 元组变成 (3, 1, 1)，方便广播
    rgb = rgb * (0.8 + 0.4 * torch.rand((), generator=generator))  # 轻微改变亮度，避免记住具体像素值
    image = torch.where(mask.unsqueeze(0), rgb, background)  # 掩码内填颜色，掩码外保留背景
    noise = torch.randn(3, size, size, generator=generator) * 0.02  # 加少量高斯噪声
    return torch.clamp(image + noise, 0.0, 1.0)  # 像素值限制在 [0, 1]


def make_train_images(num_per_concept: int, seed: int) -> torch.Tensor:  # 为每个概念生成多张训练图
    generator = torch.Generator().manual_seed(seed)  # 独立的数据随机数发生器，保证数据可复现
    images = []  # 收集所有图像
    for color, shape in CONCEPTS:  # 遍历 30 个概念
        for _ in range(num_per_concept):  # 每个概念生成 num_per_concept 张视觉变体
            images.append(render_image(color, shape, generator))  # 渲染一张并追加
    return torch.stack(images).view(NUM_CONCEPTS, num_per_concept, 3, 16, 16)  # 形状：(概念, 每概念张数, 3, 16, 16)


def make_test_images(num_groups: int, seed: int) -> torch.Tensor:  # 为每个测试组生成“每个概念一张”的图
    generator = torch.Generator().manual_seed(seed)  # 独立随机数发生器
    groups = []  # 收集每个测试组
    for _ in range(num_groups):  # 生成 num_groups 个组
        images = []  # 当前组内的 30 张图
        for color, shape in CONCEPTS:  # 每个概念取一张测试图
            images.append(render_image(color, shape, generator))  # 渲染并追加
        groups.append(torch.stack(images))  # 当前组整理成 (30, 3, 16, 16)
    return torch.stack(groups)  # 形状：(组数, 概念, 3, 16, 16)


def build_caption_data() -> tuple[dict[str, torch.Tensor], int, int]:  # 生成全部图注并编码
    token_lists = []  # 所有语言、所有概念的 token 列表，用来建共享词表
    caption_tokens = {}  # 语言 -> 每个概念的 token 列表
    for lang in LANGUAGES:  # 遍历三种语言
        per_concept = []  # 当前语言下每个概念的 token 列表
        for color, shape in CONCEPTS:  # 遍历 30 个概念
            tokens = tokenize_caption(caption_text(lang, color, shape), lang)  # 生成图注并分词
            per_concept.append(tokens)  # 记录当前概念的 token
            token_lists.append(tokens)  # 加入全局词表集合
        caption_tokens[lang] = per_concept  # 保存当前语言的图注
    vocab = build_vocab(token_lists)  # 建立三种语言共享的词表
    max_len = max(len(tokens) for tokens in token_lists)  # 所有图注中最长的 token 数
    caption_ids = {}  # 语言 -> (概念数, max_len) 的整数张量
    for lang in LANGUAGES:  # 逐语言编码
        ids = [encode_tokens(tokens, vocab, max_len) for tokens in caption_tokens[lang]]  # 每个概念转成定长 id 列表
        caption_ids[lang] = torch.tensor(ids, dtype=torch.long)  # 转成张量保存
    return caption_ids, len(vocab), max_len  # 返回图注张量、词表大小、最大长度


def sample_batch(train_images: torch.Tensor, caption_ids: dict[str, torch.Tensor], language_probs: tuple[float, float, float], generator: torch.Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:  # 取一个多语言对比学习 batch
    num_concepts = train_images.size(0)  # 概念数
    image_indices = torch.randint(0, train_images.size(1), (num_concepts,), generator=generator)  # 每个概念随机选一张视觉变体
    concept_indices = torch.arange(num_concepts)  # 概念下标 0..29
    images = train_images[concept_indices, image_indices].to(device)  # (30, 3, 16, 16)
    probs = torch.tensor(language_probs, dtype=torch.float32)  # 语言采样概率
    lang_indices = torch.multinomial(probs, num_samples=num_concepts, replacement=True, generator=generator)  # 为每个概念独立采样语言
    token_rows = []  # 收集每个概念对应语言的图注 id
    for concept_idx in range(num_concepts):  # 逐概念读取图注
        lang = LANGUAGES[int(lang_indices[concept_idx])]  # 当前概念被分到的语言
        token_rows.append(caption_ids[lang][concept_idx])  # 取该语言的图注 id
    token_ids = torch.stack(token_rows).to(device)  # (30, max_len)
    return images, token_ids  # 返回图像 batch 和图注 batch


def train_condition(name: str, language_probs: tuple[float, float, float], train_images: torch.Tensor, caption_ids: dict[str, torch.Tensor], vocab_size: int, max_len: int, seed: int, steps: int, device: torch.device) -> tuple[TinyMultilingualVLM, list[float]]:  # 训练一个数据配比条件
    torch.manual_seed(seed)  # 重新设置 CPU 随机种子，使三个条件从同一初始化开始
    if device.type == "cuda":  # 如果使用 GPU，也固定 GPU 随机数
        torch.cuda.manual_seed_all(seed)  # 对所有可见 GPU 设置随机种子
    model = TinyMultilingualVLM(vocab_size, max_len).to(device)  # 每次新初始化一个相同的双塔模型
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)  # AdamW 优化器
    data_generator = torch.Generator().manual_seed(seed + 1)  # 训练 batch 采样使用独立的随机数流
    model.train()  # 切换到训练模式
    losses = []  # 记录每一步的 loss
    for step in range(steps):  # 逐步训练
        images, token_ids = sample_batch(train_images, caption_ids, language_probs, data_generator, device)  # 取一个 batch
        image_emb, text_emb = model(images, token_ids)  # 双塔前向
        loss = symmetric_info_nce(image_emb, text_emb)  # 对称 InfoNCE 损失
        optimizer.zero_grad(set_to_none=True)  # 清空上一步梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        losses.append(loss.item())  # 记录当前 loss
    return model, losses  # 返回训练好的模型和 loss 历史


def evaluate_model(model: TinyMultilingualVLM, test_images: torch.Tensor, caption_ids: dict[str, torch.Tensor], device: torch.device) -> dict[str, tuple[float, int]]:  # 评估每个语言的检索 R@1
    model.eval()  # 切换到评估模式（BatchNorm 使用运行统计量）
    results = {}  # 语言 -> (平均准确率, 样本数)
    with torch.no_grad():  # 评估阶段关闭梯度
        text_embeddings = {}  # 缓存每种语言的文本嵌入
        for lang in LANGUAGES:  # 每种语言只编码一次文本
            text_embeddings[lang] = model.text_encoder(caption_ids[lang].to(device))  # (30, D)
        for lang in LANGUAGES:  # 逐语言检索评估
            correct = 0.0  # 累计命中数的浮点近似
            total = 0  # 累计样本数
            for group in range(TEST_GROUPS[lang]):  # 只使用该语言分配的测试组
                image_emb = model.image_encoder(test_images[group].to(device))  # (30, D)
                accuracy = retrieval_accuracy(image_emb, text_embeddings[lang])  # 当前组的 image->text top-1 准确率
                num_items = test_images.size(1)  # 每组的概念数
                correct += accuracy * num_items  # 用“准确率 × 样本数”还原命中数
                total += num_items  # 累加样本数
            results[lang] = (correct / total, total)  # 保存平均准确率和样本数
    return results  # 返回每种语言的结果


def main() -> None:  # 实验主入口
    torch.manual_seed(SEED)  # 设置全局随机种子
    device = torch.device("cpu")  # 本实验规模很小，固定用 CPU 可在 60 秒内跑完，也避免不同设备间的微小数值差异
    start_time = time.perf_counter()  # 开始计时
    caption_ids, vocab_size, max_len = build_caption_data()  # 构造三种语言的图注 id
    train_images = make_train_images(TRAIN_PER_CONCEPT, seed=SEED)  # 30×20 张训练图
    test_images = make_test_images(MAX_TEST_GROUPS, seed=2024)  # 4 组测试图，每组 30 张
    print(f"device={device}")  # 打印运行设备
    print(f"torch={torch.__version__}")  # 打印 PyTorch 版本，便于复现
    print(f"seed={SEED} steps={STEPS} train_per_concept={TRAIN_PER_CONCEPT}")  # 打印关键超参数
    print(f"languages={LANGUAGES} colors={len(COLORS)} shapes={len(SHAPES)} concepts={NUM_CONCEPTS}")  # 打印数据规模
    print(f"vocab_size={vocab_size} max_len={max_len}")  # 打印共享词表和最大序列长度
    print(f"train_images={tuple(train_images.shape)} test_images={tuple(test_images.shape)}")  # 打印图像张量形状
    print(f"test_groups={TEST_GROUPS} images_per_group={NUM_CONCEPTS}")  # 打印每语言的测试组分配
    print(f"chance={1.0 / NUM_CONCEPTS:.4f}")  # 打印 30 选 1 的随机基线
    conditions = (  # 三个训练数据配比条件
        ("en_only", (1.0, 0.0, 0.0)),  # 仅英文：西班牙文和中文只能零样本迁移
        ("mix_balanced", (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)),  # 三种语言等概率混合
        ("mix_en_heavy", (0.8, 0.1, 0.1)),  # 英语占 80%，模拟高资源语言主导的语料
    )  # 结束条件定义
    for name, probs in conditions:  # 逐个条件训练并评估
        print(f"\n[{name}] language_probs={dict(zip(LANGUAGES, probs))}")  # 打印当前条件的语言采样概率
        model, losses = train_condition(name, probs, train_images, caption_ids, vocab_size, max_len, SEED, STEPS, device)  # 训练该条件
        checkpoints = sorted({0, len(losses) // 3, 2 * len(losses) // 3, len(losses) - 1})  # 取几个均匀的 loss 检查点
        loss_parts = [f"step{idx}={losses[idx]:.4f}" for idx in checkpoints]  # 把检查点拼成字符串
        tail = sum(losses[-20:]) / min(20, len(losses))  # 最后 20 步的平均 loss
        print("loss " + " ".join(loss_parts) + f" tail20={tail:.4f}")  # 打印 loss 摘要
        results = evaluate_model(model, test_images, caption_ids, device)  # 评估所有语言
        accs = [accuracy for accuracy, _ in results.values()]  # 各语言准确率
        macro = sum(accs) / len(accs)  # 宏平均：先按语言求平均，再对语言等权平均
        total_correct = sum(accuracy * n for accuracy, n in results.values())  # 微平均的分子
        total_items = sum(n for _, n in results.values())  # 微平均的分母
        micro = total_correct / total_items  # 微平均：把所有测试样本混在一起算准确率
        for index, lang in enumerate(LANGUAGES):  # 逐语言打印结果
            accuracy, n = results[lang]  # 取出该语言的平均准确率和样本数
            tag = " zero-shot" if probs[index] == 0.0 else ""  # 训练时未出现过的语言标为零样本
            print(f"  {lang}: R@1={accuracy:.1%} n={n}{tag}")  # 打印该语言结果
        print(f"  macro={macro:.1%} micro={micro:.1%}")  # 打印宏平均和微平均
        total_params = sum(p.numel() for p in model.parameters())  # 模型总参数量
        image_params = sum(p.numel() for p in model.image_encoder.parameters())  # 图像塔参数量
        text_params = sum(p.numel() for p in model.text_encoder.parameters())  # 文本塔参数量
        print(f"  params total={total_params:,} image={image_params:,} text={text_params:,}")  # 打印参数量
    elapsed = time.perf_counter() - start_time  # 计算总运行时间
    print(f"\nelapsed_sec={elapsed:.2f}")  # 打印总耗时


if __name__ == "__main__":  # 只有直接运行脚本时才执行实验
    main()  # 调用主入口
