# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""OCR-free 文档理解机制：字符图像合成、CNN-Transformer 解码、分块基线与 2D layout 排序。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import math  # 注意力缩放使用 sqrt
import numpy as np  # 把 PIL 图像转成数组
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 导入函数式接口
try:  # 优先使用 PIL 画字符图像
    from PIL import Image, ImageDraw, ImageFont  # PIL 图像、画笔和字体
    HAS_PIL = True  # 标记 PIL 可用
except ImportError:  # 没有 PIL 时回退
    HAS_PIL = False  # 改用 torch 点阵字模

ALPHABET = "0123456789ABCDEF"  # 16 类字符
SOS_ID = 0  # 序列起始 token
CHAR_OFFSET = 1  # 字符 id 从 1 开始

FALLBACK_GLYPHS = {  # 回退用的 5x3 点阵字模
    "0": "111101101101111",  # 数字 0
    "1": "010110010010111",  # 数字 1
    "2": "111001111100111",  # 数字 2
    "3": "111001111001111",  # 数字 3
    "4": "101101111001001",  # 数字 4
    "5": "111100111001111",  # 数字 5
    "6": "111100111101111",  # 数字 6
    "7": "111001001010010",  # 数字 7
    "8": "111101111101111",  # 数字 8
    "9": "111101111001111",  # 数字 9
    "A": "010101111101101",  # 字母 A
    "B": "110101110101110",  # 字母 B
    "C": "011100100100011",  # 字母 C
    "D": "110101101101110",  # 字母 D
    "E": "111100111100111",  # 字母 E
    "F": "111100111100100",  # 字母 F
}  # 结束点阵表


def _render_pil(texts: list[str], cell: int, height: int, margin: int, seed: int) -> torch.Tensor:  # PIL 渲染字符串
    """每张图由若干 32x(cell) 的字符格组成，整串再随机平移，模拟文档切分不齐。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定抖动种子
    font = ImageFont.load_default(size=height - 8)  # 24px 字体
    images = []  # 保存图像张量
    for text in texts:  # 逐条字符串
        width = cell * len(text)  # 目标图像宽度
        base = 2 * margin + 2  # 字符串左端在画布上的位置
        canvas = Image.new("L", (width + 2 * margin, height), 255)  # 白底大画布
        draw = ImageDraw.Draw(canvas)  # 创建画笔
        for i, ch in enumerate(text):  # 逐字符绘制
            jitter_x = int(torch.randint(-2, 3, (1,), generator=generator))  # 横向抖动
            jitter_y = int(torch.randint(-2, 3, (1,), generator=generator))  # 纵向抖动
            draw.text((base + i * cell + jitter_x, 2 + jitter_y), ch, fill=0, font=font)  # 画字符
        shift = int(torch.randint(0, 2 * margin + 1, (1,), generator=generator))  # 整串平移量
        crop = canvas.crop((shift, 0, shift + width, height))  # 裁出固定宽度
        array = np.asarray(crop, dtype=np.float32) / 255.0  # 转 [0,1] 灰度
        images.append(torch.from_numpy(array).unsqueeze(0))  # (1,H,W)
    return torch.stack(images)  # (N,1,H,W)


def _render_torch(texts: list[str], cell: int, height: int, margin: int, seed: int) -> torch.Tensor:  # torch 点阵渲染
    """PIL 不可用时的回退：5x3 字模放大后贴到画布。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定抖动种子
    scale_x = max(1, (cell - 16) // 3)  # 字模横向放大倍数
    scale_y = max(1, (height - 4) // 5)  # 字模纵向放大倍数
    images = []  # 保存图像张量
    for text in texts:  # 逐条字符串
        width = cell * len(text)  # 目标宽度
        base = 2 * margin + 2  # 字符串左端在画布上的位置
        canvas = torch.ones(height, width + 2 * margin)  # 白底画布
        for i, ch in enumerate(text):  # 逐字符
            bits = torch.tensor([int(bit) for bit in FALLBACK_GLYPHS[ch]], dtype=torch.float32).view(5, 3)  # 5x3 字模
            glyph = bits.repeat_interleave(scale_y, dim=0).repeat_interleave(scale_x, dim=1)  # 放大字模
            jitter_x = int(torch.randint(-2, 3, (1,), generator=generator))  # 横向抖动
            jitter_y = int(torch.randint(-1, 2, (1,), generator=generator))  # 纵向抖动
            x0 = base + i * cell + jitter_x  # 字符左上 x
            y0 = (height - glyph.size(0)) // 2 + jitter_y  # 字符左上 y
            x0 = max(0, min(canvas.size(1) - glyph.size(1), x0))  # 限制在画布内
            y0 = max(0, min(height - glyph.size(0), y0))  # 限制在画布内
            canvas[y0:y0 + glyph.size(0), x0:x0 + glyph.size(1)] = 1.0 - glyph  # 贴入反色字符
        shift = int(torch.randint(0, 2 * margin + 1, (1,), generator=generator))  # 整串平移量
        images.append(canvas[:, shift:shift + width].unsqueeze(0))  # 裁出 (1,H,W)
    return torch.stack(images)  # (N,1,H,W)


def render_strings(texts: list[str], cell: int, height: int, margin: int, seed: int) -> torch.Tensor:  # 选择渲染后端
    """有 PIL 用 PIL，否则用 torch 点阵。"""  # 函数说明
    if HAS_PIL:  # 有 PIL
        return _render_pil(texts, cell, height, margin, seed)  # PIL 渲染
    return _render_torch(texts, cell, height, margin, seed)  # torch 回退


def make_string_images(n_samples: int, length: int, cell: int, height: int, margin: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, list[str]]:  # 合成字符图像集
    """随机采样字符串并渲染，返回图像、字符 id 与原始文本。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定字符串采样
    index = torch.randint(0, len(ALPHABET), (n_samples, length), generator=generator)  # (N,L) 字符下标
    texts = ["".join(ALPHABET[int(k)] for k in row) for row in index]  # 字符串列表
    images = render_strings(texts, cell, height, margin, seed + 1)  # 渲染图像
    labels = index + CHAR_OFFSET  # 字符 id 从 1 开始
    return images, labels, texts  # 返回图像、标签、文本


def ids_to_text(ids, alphabet: str = ALPHABET) -> str:  # 字符 id 转字符串
    """无效 id 用 ? 代替。"""  # 函数说明
    chars = []  # 字符列表
    for token in ids:  # 逐个 id
        index = int(token) - CHAR_OFFSET  # 减去偏移
        chars.append(alphabet[index] if 0 <= index < len(alphabet) else "?")  # 映射为字符
    return "".join(chars)  # 拼接


def edit_distance(a: list[int], b: list[int]) -> int:  # Levenshtein 编辑距离
    """用于字符错误率，a/b 为字符 id 序列。"""  # 函数说明
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]  # 动态规划表
    for i in range(len(a) + 1):  # 初始化第一列
        dp[i][0] = i  # 删除操作
    for j in range(len(b) + 1):  # 初始化第一行
        dp[0][j] = j  # 插入操作
    for i in range(1, len(a) + 1):  # 逐行
        for j in range(1, len(b) + 1):  # 逐列
            cost = 0 if a[i - 1] == b[j - 1] else 1  # 替换代价
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)  # 三种操作取最小
    return dp[-1][-1]  # 编辑距离


def exact_match(pred: torch.Tensor, target: torch.Tensor) -> float:  # 整串完全匹配率
    """每个样本所有字符都对才算命中。"""  # 函数说明
    return (pred == target).all(dim=1).float().mean().item()  # 全对比例


def character_error_rate(pred: torch.Tensor, target: torch.Tensor) -> float:  # 字符错误率
    """所有样本的编辑距离之和 / 目标字符总数。"""  # 函数说明
    edits = 0  # 累计编辑距离
    total = 0  # 累计字符数
    for p, t in zip(pred.tolist(), target.tolist()):  # 逐样本
        edits += edit_distance(p, t)  # 累加编辑距离
        total += len(t)  # 累加目标长度
    return edits / max(total, 1)  # 归一化


def scaled_dot_product_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, causal: bool = False) -> torch.Tensor:  # 手写缩放点积注意力
    """query/key/value 形状 (B,H,L,Dh)，causal 时加因果 mask。"""  # 函数说明
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))  # (B,H,Lq,Lk)
    if causal:  # 自回归解码需要因果 mask
        length = query.size(-2)  # 查询长度
        key_length = key.size(-2)  # 键长度
        mask = torch.triu(torch.ones(length, key_length, device=query.device, dtype=torch.bool), diagonal=1)  # 上三角 True
        scores = scores.masked_fill(mask, -1e9)  # 屏蔽未来位置
    attention = torch.softmax(scores, dim=-1)  # 归一化权重
    return attention @ value  # 加权求和


class MultiHeadAttention(nn.Module):  # 多头注意力
    """自带 q/k/v 投影，自注意力时三路输入相同，交叉注意力时 k/v 来自编码器。"""  # 类说明
    def __init__(self, dim: int, heads: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.heads = heads  # 头数
        self.head_dim = dim // heads  # 每头维度
        self.q_proj = nn.Linear(dim, dim)  # 查询投影
        self.k_proj = nn.Linear(dim, dim)  # 键投影
        self.v_proj = nn.Linear(dim, dim)  # 值投影
        self.out_proj = nn.Linear(dim, dim)  # 输出投影
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, causal: bool = False) -> torch.Tensor:  # 前向
        batch = query.size(0)  # batch 大小
        q = self.q_proj(query).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)  # (B,H,Lq,Dh)
        k = self.k_proj(key).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)  # (B,H,Lk,Dh)
        v = self.v_proj(value).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)  # (B,H,Lv,Dh)
        out = scaled_dot_product_attention(q, k, v, causal)  # (B,H,Lq,Dh)
        out = out.transpose(1, 2).contiguous().view(batch, -1, self.heads * self.head_dim)  # 合并头
        return self.out_proj(out)  # (B,Lq,dim)


class DecoderLayer(nn.Module):  # 一个 Transformer decoder 层
    """pre-LN：因果自注意力 + 交叉注意力 + FFN，各带残差。"""  # 类说明
    def __init__(self, dim: int, heads: int, ff_dim: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.self_attn = MultiHeadAttention(dim, heads)  # 自注意力
        self.cross_attn = MultiHeadAttention(dim, heads)  # 交叉注意力
        self.norm1 = nn.LayerNorm(dim)  # self-attn 前归一化
        self.norm2 = nn.LayerNorm(dim)  # cross-attn 前归一化
        self.norm3 = nn.LayerNorm(dim)  # FFN 前归一化
        self.ffn = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Linear(ff_dim, dim))  # 前馈网络
    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:  # 前向
        hidden = self.norm1(x)  # 归一化
        x = x + self.self_attn(hidden, hidden, hidden, causal=True)  # 因果自注意力
        hidden = self.norm2(x)  # 归一化
        x = x + self.cross_attn(hidden, memory, memory)  # 读取图像特征
        x = x + self.ffn(self.norm3(x))  # FFN 残差
        return x  # (B,T,dim)


class ImageEncoder(nn.Module):  # CNN 图像编码器
    """三次 stride=2 卷积把宽度降到 1/8，高度池化掉，得到 token 序列。"""  # 类说明
    def __init__(self, dim: int = 64, channels: tuple[int, int, int] = (16, 32, 64)) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.conv = nn.Sequential(  # 三层卷积
            nn.Conv2d(1, channels[0], kernel_size=3, stride=2, padding=1),  # 1->16
            nn.ReLU(),  # 激活
            nn.Conv2d(channels[0], channels[1], kernel_size=3, stride=2, padding=1),  # 16->32
            nn.ReLU(),  # 激活
            nn.Conv2d(channels[1], channels[2], kernel_size=3, stride=2, padding=1),  # 32->64
            nn.ReLU(),  # 激活
        )  # 结束卷积
        self.proj = nn.Linear(channels[2], dim)  # 通道投影
    def forward(self, image: torch.Tensor) -> torch.Tensor:  # 前向
        features = self.conv(image)  # (B,C,H',W')
        features = features.mean(dim=2)  # 高度方向平均 (B,C,W')
        tokens = features.transpose(1, 2)  # (B,W',C)
        return self.proj(tokens)  # (B,W',dim)


class Seq2SeqOCR(nn.Module):  # OCR-free seq2seq 模型
    """CNN 编码图像，Transformer decoder 带图像交叉注意力，自回归输出字符。"""  # 类说明
    def __init__(self, vocab_size: int, target_len: int, dim: int = 64, heads: int = 4, ff_dim: int = 128, layers: int = 2) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.vocab_size = vocab_size  # 词表大小
        self.target_len = target_len  # 输出字符数
        self.encoder = ImageEncoder(dim)  # 图像编码器
        self.memory_pos = nn.Parameter(torch.randn(1, 64, dim) * 0.02)  # 编码器 token 位置编码
        self.token_embed = nn.Embedding(vocab_size, dim)  # 输入 token 嵌入
        self.pos_embed = nn.Parameter(torch.randn(1, target_len, dim) * 0.02)  # 解码位置编码
        self.layers = nn.ModuleList([DecoderLayer(dim, heads, ff_dim) for _ in range(layers)])  # decoder 层
        self.norm = nn.LayerNorm(dim)  # 输出前归一化
        self.head = nn.Linear(dim, vocab_size)  # 字符分类头
    def encode(self, image: torch.Tensor) -> torch.Tensor:  # 图像编码
        memory = self.encoder(image)  # (B,Tm,dim)
        return memory + self.memory_pos[:, :memory.size(1)]  # 加位置编码
    def decode(self, tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:  # 解码
        x = self.token_embed(tokens) + self.pos_embed[:, :tokens.size(1)]  # 词嵌入加位置
        for layer in self.layers:  # 逐层
            x = layer(x, memory)  # 自注意 + 交叉注意
        return self.head(self.norm(x))  # (B,T,vocab)
    def forward(self, image: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:  # teacher forcing 前向
        return self.decode(tokens, self.encode(image))  # (B,T,vocab)
    @torch.no_grad()  # 贪心解码不需要梯度
    def greedy_decode(self, image: torch.Tensor) -> torch.Tensor:  # 贪心解码
        memory = self.encode(image)  # 编码一次
        tokens = torch.full((image.size(0), 1), SOS_ID, dtype=torch.long, device=image.device)  # 起始 token
        for _ in range(self.target_len):  # 逐步生成
            logits = self.decode(tokens, memory)[:, -1]  # 最后一步 logits
            next_token = logits.argmax(dim=-1, keepdim=True)  # 贪心选字符
            tokens = torch.cat([tokens, next_token], dim=1)  # 追加 token
        return tokens[:, 1:]  # 去掉 SOS


class ChunkClassifier(nn.Module):  # 分块分类基线
    """把图像等宽切成字符格，共享 CNN 后逐格分类，不使用上下文字符关系。"""  # 类说明
    def __init__(self, vocab_size: int, n_chunks: int, cell: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.vocab_size = vocab_size  # 词表大小
        self.n_chunks = n_chunks  # 字符格数
        self.cell = cell  # 每格宽度
        self.conv = nn.Sequential(  # 三层卷积
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 1->16
            nn.ReLU(),  # 激活
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 16->32
            nn.ReLU(),  # 激活
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 32->64
            nn.ReLU(),  # 激活
        )  # 结束卷积
        self.pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化
        self.head = nn.Linear(64, vocab_size)  # 分类头
    def forward(self, image: torch.Tensor) -> torch.Tensor:  # 前向
        batch = image.size(0)  # batch 大小
        chunks = image.view(batch, 1, image.size(2), self.n_chunks, self.cell)  # (B,1,H,chunks,cell)
        chunks = chunks.permute(0, 3, 1, 2, 4).reshape(batch * self.n_chunks, 1, image.size(2), self.cell)  # (B*chunks,1,H,cell)
        features = self.pool(self.conv(chunks)).flatten(1)  # (B*chunks,64)
        logits = self.head(features).view(batch, self.n_chunks, -1)  # (B,T,vocab)
        return logits  # 逐格 logits


def train_seq2seq(model: Seq2SeqOCR, images: torch.Tensor, labels: torch.Tensor, steps: int, batch: int, lr: float, seed: int) -> list[float]:  # 训练 seq2seq
    """teacher forcing：输入 SOS+前 T-1 个字符，预测后 T-1 个字符与最后一个字符。"""  # 函数说明
    generator = torch.Generator(device=images.device).manual_seed(seed)  # 固定采样
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam
    losses: list[float] = []  # 记录损失
    model.train()  # 训练模式
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, images.size(0), (batch,), generator=generator, device=images.device)  # 批下标
        sos = torch.full((batch, 1), SOS_ID, dtype=torch.long, device=images.device)  # SOS 列
        tokens_in = torch.cat([sos, labels[index][:, :-1]], dim=1)  # (B,T) 解码器输入
        logits = model(images[index], tokens_in)  # (B,T,vocab)
        loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), labels[index].reshape(-1))  # 逐字符交叉熵
        optimizer.zero_grad()  # 清梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新
        losses.append(loss.item())  # 记录
    return losses  # 返回损失


def train_chunk_baseline(model: ChunkClassifier, images: torch.Tensor, labels: torch.Tensor, steps: int, batch: int, lr: float, seed: int) -> list[float]:  # 训练分块基线
    """每格独立做字符分类。"""  # 函数说明
    generator = torch.Generator(device=images.device).manual_seed(seed)  # 固定采样
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam
    losses: list[float] = []  # 记录损失
    model.train()  # 训练模式
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, images.size(0), (batch,), generator=generator, device=images.device)  # 批下标
        logits = model(images[index])  # (B,T,vocab)
        loss = F.cross_entropy(logits.reshape(-1, model.vocab_size), labels[index].reshape(-1))  # 逐格交叉熵
        optimizer.zero_grad()  # 清梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新
        losses.append(loss.item())  # 记录
    return losses  # 返回损失


@torch.no_grad()  # 评估不需要梯度
def evaluate_ocr(model, images: torch.Tensor, labels: torch.Tensor) -> tuple[float, float, torch.Tensor]:  # 评估 OCR 模型
    """返回 exact match、字符错误率与预测 id。"""  # 函数说明
    model.eval()  # 评估模式
    if isinstance(model, Seq2SeqOCR):  # seq2seq 用贪心解码
        predicates = model.greedy_decode(images)  # (B,T)
    else:  # 分块基线直接 argmax
        predicates = model(images).argmax(dim=-1)  # (B,T)
    return exact_match(predicates, labels), character_error_rate(predicates, labels), predicates  # 汇总


def make_layout_pages(n_pages: int, n_boxes: int, cols: int, rows: int, vocab: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:  # 合成版面页
    """每页在 cols x rows 格子里随机选 n_boxes 个格子，坐标归一化到 [0,1]。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定采样
    n_cells = cols * rows  # 格子总数
    cell_ids = torch.stack([torch.randperm(n_cells, generator=generator)[:n_boxes] for _ in range(n_pages)])  # (P,N)
    row = cell_ids // cols  # 行号
    col = cell_ids % cols  # 列号
    x = col.float() / max(cols - 1, 1)  # 归一化横坐标
    y = row.float() / max(rows - 1, 1)  # 归一化纵坐标
    boxes = torch.stack([x, y], dim=-1)  # (P,N,2)
    words = torch.randint(0, vocab, (n_pages, n_boxes), generator=generator)  # (P,N) 随机词 id
    return words, boxes  # 返回词与框


def reading_order_ranks(boxes: torch.Tensor) -> torch.Tensor:  # 计算阅读顺序名次
    """先按 y 再按 x 排序，返回每个 token 的名次 (0-based)。"""  # 函数说明
    key = boxes[..., 1] * 1000.0 + boxes[..., 0]  # 阅读顺序键
    order = key.argsort(dim=1)  # 排序后的 token 下标
    return order.argsort(dim=1)  # 每个 token 的名次


class LayoutRanker(nn.Module):  # 成对布局排序器
    """对任意 token 对 (i,j) 输出 i 是否在 j 前的 logit；mode 控制相对位置特征维度。"""  # 类说明
    def __init__(self, vocab: int, n_boxes: int, mode: str = "2d", word_dim: int = 8, pos_dim: int = 8, hidden: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.mode = mode  # none / 1d / 2d
        self.word_embed = nn.Embedding(vocab, word_dim)  # 词嵌入
        self.pos_embed = nn.Embedding(n_boxes, pos_dim)  # 一维序列位置嵌入
        rel_dim = {"none": 0, "1d": 1, "2d": 4}[mode]  # 相对位置特征维度
        input_dim = 2 * word_dim + 2 * pos_dim + rel_dim  # 成对特征维度
        self.mlp = nn.Sequential(  # 成对打分 MLP
            nn.Linear(input_dim, hidden),  # 第一层
            nn.ReLU(),  # 激活
            nn.Linear(hidden, hidden),  # 第二层
            nn.ReLU(),  # 激活
            nn.Linear(hidden, 1),  # 输出 logit
        )  # 结束 MLP
    def forward(self, words: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:  # 前向
        batch, n_boxes = words.shape  # 页码与 token 数
        i_idx = torch.arange(n_boxes, device=words.device).repeat_interleave(n_boxes)  # 所有 i
        j_idx = torch.arange(n_boxes, device=words.device).repeat(n_boxes)  # 所有 j
        e = self.word_embed(words)  # (P,N,word_dim)
        p = self.pos_embed(torch.arange(n_boxes, device=words.device))  # (N,pos_dim)
        e_i = e[:, i_idx]  # (P,N*N,word_dim)
        e_j = e[:, j_idx]  # (P,N*N,word_dim)
        p_i = p[i_idx].unsqueeze(0).expand(batch, -1, -1)  # (P,N*N,pos_dim)
        p_j = p[j_idx].unsqueeze(0).expand(batch, -1, -1)  # (P,N*N,pos_dim)
        parts = [e_i, e_j, p_i, p_j]  # 基础特征
        if self.mode == "1d":  # 只用纵向相对位置
            dy = boxes[:, j_idx, 1] - boxes[:, i_idx, 1]  # y_j - y_i
            parts.append(dy.unsqueeze(-1))  # 加入 dy
        elif self.mode == "2d":  # 二维相对位置编码
            dx = boxes[:, j_idx, 0] - boxes[:, i_idx, 0]  # x_j - x_i
            dy = boxes[:, j_idx, 1] - boxes[:, i_idx, 1]  # y_j - y_i
            parts.append(torch.stack([dx, dy, dx.abs(), dy.abs()], dim=-1))  # 加入二维特征
        features = torch.cat(parts, dim=-1)  # (P,N*N,F)
        return self.mlp(features).squeeze(-1).view(batch, n_boxes, n_boxes)  # (P,N,N) 成对 logit


def train_layout_ranker(model: LayoutRanker, words: torch.Tensor, boxes: torch.Tensor, steps: int, batch: int, lr: float, seed: int) -> list[float]:  # 训练布局排序器
    """对角线的自对不参与损失；标签是 rank_i < rank_j。"""  # 函数说明
    generator = torch.Generator(device=words.device).manual_seed(seed)  # 固定采样
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # Adam
    ranks = reading_order_ranks(boxes)  # (P,N)
    labels_all = (ranks.unsqueeze(2) < ranks.unsqueeze(1)).float()  # (P,N,N) 真实先后
    n_boxes = words.size(1)  # token 数
    eye = torch.eye(n_boxes, dtype=torch.bool, device=words.device)  # 对角 mask
    losses: list[float] = []  # 记录损失
    model.train()  # 训练模式
    for _ in range(steps):  # 训练循环
        index = torch.randint(0, words.size(0), (batch,), generator=generator, device=words.device)  # 批下标
        logits = model(words[index], boxes[index])  # (B,N,N)
        labels = labels_all[index]  # (B,N,N)
        mask = ~eye.unsqueeze(0).expand_as(labels)  # 去掉对角线
        loss = F.binary_cross_entropy_with_logits(logits[mask], labels[mask])  # 成对二分类
        optimizer.zero_grad()  # 清梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新
        losses.append(loss.item())  # 记录
    return losses  # 返回损失


@torch.no_grad()  # 评估不需要梯度
def layout_metrics(model: LayoutRanker, words: torch.Tensor, boxes: torch.Tensor) -> dict[str, float]:  # 评估布局排序
    """成对准确率、整页顺序全对率、首 token 命中率。"""  # 函数说明
    model.eval()  # 评估模式
    ranks = reading_order_ranks(boxes)  # 真实名次
    n_boxes = words.size(1)  # token 数
    eye = torch.eye(n_boxes, dtype=torch.bool, device=words.device)  # 对角 mask
    probs = torch.sigmoid(model(words, boxes))  # (P,N,N) 成对概率
    labels = (ranks.unsqueeze(2) < ranks.unsqueeze(1)).float()  # 真实先后
    mask = ~eye.unsqueeze(0).expand_as(labels)  # 去掉对角线
    pairwise = ((probs > 0.5).float() == labels)[mask].float().mean().item()  # 成对准确率
    scores = probs.masked_fill(eye.unsqueeze(0), 0.0).sum(dim=-1)  # 每个 token 的胜出分
    predicted_order = scores.argsort(dim=-1, descending=True)  # 预测阅读顺序
    gold_order = ranks.argsort(dim=-1)  # 真实阅读顺序
    exact = (predicted_order == gold_order).all(dim=1).float().mean().item()  # 整页顺序全对
    top1 = (predicted_order[:, 0] == gold_order[:, 0]).float().mean().item()  # 首个 token 命中
    return {"pairwise": pairwise, "exact_order": exact, "top1": top1}  # 汇总


def total_params(model: nn.Module) -> int:  # 统计参数量
    return sum(p.numel() for p in model.parameters())  # 逐个参数累加
