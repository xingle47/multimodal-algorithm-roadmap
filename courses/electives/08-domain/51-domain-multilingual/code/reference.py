"""Reference implementation: synthetic multilingual image-text retrieval.

这是课程 51 的可读参考实现，与 impl/core.py 同源：用一个共享的双塔把图像
和三种语言的图注映射到 64 维单位向量，再用对称 InfoNCE 训练。它借用了
PaLI 式多语言图文联合训练的问题设定，但故意做得很小、很确定；它不是
PaLI 的架构——PaLI 是生成式 image+text-to-text 编码器—解码器，而本参考
实现用 CLIP 式对比损失。完整差异见 impl/README.md。
"""

from __future__ import annotations  # 允许类型注解延迟求值，方便写 list[str] 等类型
import torch  # 导入 PyTorch 主包
from torch import nn  # 导入 nn，后面会用到 Conv2d、Embedding、TransformerEncoder 等
import torch.nn.functional as F  # 导入函数式接口，例如 gelu、normalize、cross_entropy

PAD_ID = 0  # 词表第 0 项固定给补齐符 <pad>
TEMPERATURE = 0.07  # InfoNCE 的温度系数；越小，softmax 越尖


def tokenize_caption(text: str, lang: str) -> list[str]:  # 把一句图注切成 token
    """Chinese is split into characters; other languages are split into words."""
    if lang == "zh":  # 中文没有空格分隔，这里按字符切分，模拟字符级 tokenizer
        return list(text)  # list(str) 会把每个汉字都变成单独 token
    return text.lower().split()  # 英文/西班牙文转小写后按空白切词；西班牙文重音字符保留


def build_vocab(token_lists: list[list[str]]) -> dict[str, int]:  # 建立所有语言共享的词表
    tokens = sorted({token for tokens in token_lists for token in tokens})  # 集合去重后排序，保证可复现
    vocab = {"<pad>": PAD_ID}  # 先放入补齐符，它的编号固定为 0
    for token in tokens:  # 按排序后的顺序给每个 token 分配编号
        vocab[token] = len(vocab)  # 当前词表长度恰好是下一个空余编号
    return vocab  # 返回 token 字符串到整数 id 的映射


def encode_tokens(tokens: list[str], vocab: dict[str, int], max_len: int) -> list[int]:  # 把一条图注的 token 转成定长 id
    ids = [vocab[token] for token in tokens][:max_len]  # 查表；超过 max_len 的部分截断
    ids = ids + [PAD_ID] * (max_len - len(ids))  # 在右侧补 <pad>，使长度固定为 max_len
    return ids  # 返回整数 id 列表


class TinyImageEncoder(nn.Module):  # 很小的卷积图像编码器
    """Map a 16x16 RGB image to a normalized embedding."""

    def __init__(self, out_dim: int = 64) -> None:  # out_dim 是图文对齐空间的维度
        super().__init__()  # 调用 nn.Module 的构造函数，注册参数
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)  # 16x16 -> 8x8，提取颜色和边缘
        self.bn1 = nn.BatchNorm2d(32)  # 批归一化，让小模型训练更稳定
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # 8x8 -> 4x4，提取形状组合
        self.bn2 = nn.BatchNorm2d(64)  # 第二个批归一化
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)  # 4x4 -> 2x2
        self.bn3 = nn.BatchNorm2d(64)  # 第三个批归一化
        self.proj = nn.Linear(64, out_dim)  # 把全局池化后的 64 维映射到对齐空间
        self.norm = nn.LayerNorm(out_dim)  # 对投影结果做层归一化

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images 形状为 (B, 3, 16, 16)
        x = F.gelu(self.bn1(self.conv1(images)))  # (B, 32, 8, 8)
        x = F.gelu(self.bn2(self.conv2(x)))  # (B, 64, 4, 4)
        x = F.gelu(self.bn3(self.conv3(x)))  # (B, 64, 2, 2)
        x = x.mean(dim=(2, 3))  # 对 H、W 两个空间维求平均，得到 (B, 64)
        x = self.norm(self.proj(x))  # 线性投影后再做层归一化
        return F.normalize(x, dim=-1)  # 归一化为单位向量，点积就是余弦相似度


class TinyTextEncoder(nn.Module):  # 共享的多语言文本编码器：所有语言共用同一套参数
    """Embed tokens, apply one Transformer layer, then mask-aware mean pooling."""

    def __init__(self, vocab_size: int, max_len: int, out_dim: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 调用父类初始化
        self.token_embedding = nn.Embedding(vocab_size, out_dim, padding_idx=PAD_ID)  # 每个 token 一个向量；<pad> 固定为零向量
        self.position_embedding = nn.Embedding(max_len, out_dim)  # 可学习的位置编码，三种语言共享
        layer = nn.TransformerEncoderLayer(  # 构造一个单层 Transformer 编码器层
            d_model=out_dim,  # 隐藏维度必须与图像嵌入维度一致
            nhead=n_heads,  # 注意力头数
            dim_feedforward=out_dim * 2,  # 前馈网络内部维度，保持较小
            dropout=0.0,  # 这个 toy 不用 dropout，便于观察拟合
            activation="gelu",  # 使用 GELU 激活
            batch_first=True,  # 输入张量形状为 (B, L, D)
            norm_first=True,  # pre-norm，更接近现代 Transformer 的实现
        )  # 结束 EncoderLayer 的构造
        self.encoder = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)  # 只堆叠 1 层；关闭嵌套张量以消除 pre-norm 警告
        self.norm = nn.LayerNorm(out_dim)  # 池化后的层归一化
        self.proj = nn.Linear(out_dim, out_dim)  # 输出投影，把文本嵌入送入共享空间

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:  # token_ids 形状为 (B, L)
        pad_mask = token_ids.eq(PAD_ID)  # (B, L) 布尔矩阵，True 表示补齐位置
        positions = torch.arange(token_ids.size(1), device=token_ids.device)  # 位置下标 0..L-1
        x = self.token_embedding(token_ids) + self.position_embedding(positions).unsqueeze(0)  # 查表并加位置编码，得到 (B, L, D)
        x = self.encoder(x, src_key_padding_mask=pad_mask)  # 在自注意力中屏蔽补齐位置
        valid = (~pad_mask).unsqueeze(-1).type_as(x)  # (B, L, 1) 的 0/1 权重，有效 token 为 1
        x = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)  # 只对有效 token 做平均池化，得到 (B, D)
        x = self.norm(self.proj(x))  # 投影后再做层归一化
        return F.normalize(x, dim=-1)  # 输出单位向量，便于与图像嵌入做点积


class TinyMultilingualVLM(nn.Module):  # 共享图像塔 + 共享多语言文本塔
    """A two-tower retriever with one vision encoder and one multilingual text encoder."""

    def __init__(self, vocab_size: int, max_len: int, out_dim: int = 64, n_heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 调用父类初始化
        self.image_encoder = TinyImageEncoder(out_dim)  # 图像编码器对所有语言共用
        self.text_encoder = TinyTextEncoder(vocab_size, max_len, out_dim, n_heads)  # 文本编码器对所有语言共用

    def forward(self, images: torch.Tensor, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 双塔前向
        image_emb = self.image_encoder(images)  # (B, D)
        text_emb = self.text_encoder(token_ids)  # (B, D)
        return image_emb, text_emb  # 两个嵌入位于同一个 D 维空间


def symmetric_info_nce(image_emb: torch.Tensor, text_emb: torch.Tensor, temperature: float = TEMPERATURE) -> torch.Tensor:  # 对称 InfoNCE 对比损失
    logits = image_emb @ text_emb.transpose(0, 1) / temperature  # (B, B) 相似度矩阵，对角线为正确配对
    labels = torch.arange(image_emb.size(0), device=image_emb.device)  # 正确配对的下标是 0..B-1
    loss_i2t = F.cross_entropy(logits, labels)  # 图像到文本方向：每张图在 B 段文本中找自己
    loss_t2i = F.cross_entropy(logits.transpose(0, 1), labels)  # 文本到图像方向：每段文本在 B 张图中找自己
    return 0.5 * (loss_i2t + loss_t2i)  # 两个方向取平均


def retrieval_accuracy(image_emb: torch.Tensor, text_emb: torch.Tensor) -> float:  # 计算“图像 -> 文本”的 top-1 检索准确率
    sim = image_emb @ text_emb.transpose(0, 1)  # (B, B) 余弦相似度矩阵
    pred = sim.argmax(dim=1)  # 每张图选出相似度最高的文本下标
    labels = torch.arange(image_emb.size(0), device=image_emb.device)  # 正确文本的下标
    return (pred == labels).float().mean().item()  # 命中比例转成 Python float


def macro_average(per_language_accuracy: dict[str, float]) -> float:  # 计算多语言宏平均准确率
    """对每个语言等权平均，避免高资源语言的大测试集掩盖低资源语言。"""
    if not per_language_accuracy:  # 空字典时避免除零
        return 0.0  # 没有语言就没有可报告的准确率
    return sum(per_language_accuracy.values()) / len(per_language_accuracy)  # 语言等权平均
