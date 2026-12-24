# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""VQ-VAE 机制实验：向量量化器（STE/commitment/EMA/死码）与小卷积自编码器。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值

import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 函数式接口


def load_cifar_tiny(path: str = "data/cifar10_tiny.pt") -> tuple[torch.Tensor, torch.Tensor]:  # 读取本地 CIFAR-10 子集
    """从仓库 data/ 读取 2048 张 32x32 图并归一化到 [-1,1]，不联网、不下载。"""  # 函数说明
    payload = torch.load(path, weights_only=False)  # 本地文件，无需网络
    images = payload["train_images"].float().div(255.0).mul(2.0).sub(1.0)  # [0,1] -> [-1,1]
    labels = payload["train_labels"].long()  # 类别标签
    return images, labels  # 返回 (N,3,32,32) 与 (N,)


def nearest_code(x: torch.Tensor, codebook: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 距离计算与最近邻
    """返回每个向量最近的码索引和完整距离矩阵。"""  # 函数说明
    x_flat = x.reshape(-1, codebook.shape[1])  # 展平为 (N,D)
    dist = torch.cdist(x_flat, codebook)  # (N,K) 欧氏距离
    indices = dist.argmin(dim=1)  # 最近邻索引 (N,)
    return indices, dist  # 返回索引与距离


def codebook_stats(indices: torch.Tensor, num_codes: int) -> dict[str, float]:  # codebook 使用情况
    """统计使用率、perplexity 与死码比例。"""  # 函数说明
    counts = torch.bincount(indices.reshape(-1), minlength=num_codes).float()  # 每个码的命中次数
    probs = counts / counts.sum().clamp(min=1.0)  # 经验分布
    perplexity = torch.exp(-(probs * torch.log(probs.clamp(min=1e-10))).sum()).item()  # exp(负熵)
    usage_rate = (counts > 0).float().mean().item()  # 至少命中一次的码比例
    num_used = int((counts > 0).sum().item())  # 实际使用的码数量
    return {"usage_rate": usage_rate, "perplexity": perplexity, "num_used": num_used}  # 汇总指标


class VectorQuantizer(nn.Module):  # 向量量化器
    """最近邻查表、STE 直通、commitment 损失；可选 EMA 码本与死码重置。"""  # 类说明

    def __init__(self, num_codes: int = 64, code_dim: int = 64, commitment: float = 0.25, decay: float = 0.99, eps: float = 1e-5, use_ema: bool = False, reset_dead: bool = False) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.num_codes = num_codes  # 码本大小 K
        self.code_dim = code_dim  # 码向量维度 D
        self.commitment = commitment  # commitment 损失权重 β
        self.decay = decay  # EMA 衰减系数
        self.eps = eps  # 数值稳定项
        self.use_ema = use_ema  # 是否用 EMA 更新码本
        self.reset_dead = reset_dead  # 是否重置死码
        self.dead_resets = 0  # 累计重置的死码数量
        init = torch.empty(num_codes, code_dim).uniform_(-1.0 / num_codes, 1.0 / num_codes)  # 小随机初始化
        if use_ema:  # EMA 模式
            self.register_buffer("codebook", init)  # 码本作为 buffer
            self.register_buffer("ema_count", torch.zeros(num_codes))  # 每个码的衰减计数
            self.register_buffer("ema_sum", torch.zeros(num_codes, code_dim))  # 每个码的衰减向量和
            self.register_buffer("step", torch.zeros((), dtype=torch.long))  # 训练步数
        else:  # 梯度模式
            self.codebook = nn.Parameter(init)  # 码本作为可学习参数
        self.last_codebook_loss = 0.0  # 最近一次码本损失（日志用）

    @torch.no_grad()  # 统计更新不需要梯度
    def _ema_update(self, x_flat: torch.Tensor, indices: torch.Tensor) -> None:  # EMA 更新码本
        one_hot = F.one_hot(indices, self.num_codes).float()  # (N,K) 独热
        counts = one_hot.sum(dim=0)  # 每个码本步被分配的次数 (K,)
        sums = one_hot.t() @ x_flat  # 每个码本步被分配的向量和 (K,D)
        self.ema_count.mul_(self.decay).add_(counts, alpha=1.0 - self.decay)  # 衰减计数
        self.ema_sum.mul_(self.decay).add_(sums, alpha=1.0 - self.decay)  # 衰减向量和
        denom = self.ema_count.unsqueeze(1) + self.eps  # 分母 (K,1)
        new_codes = self.ema_sum / denom  # 归一化后的均值 (K,D)
        used = (self.ema_count > self.eps).unsqueeze(1)  # 被命中过的码
        self.codebook.copy_(torch.where(used, new_codes, self.codebook))  # 未命中过的码保持原值
        self.step.add_(1)  # 步数 +1

    @torch.no_grad()  # 重置不需要梯度
    def reset_dead_codes(self, x: torch.Tensor, threshold: float = 0.1, warmup: int = 20) -> int:  # 用当前样本替换死码
        """把计数低于阈值比例的码替换为当前 batch 的随机编码向量。"""  # 函数说明
        if not self.use_ema:  # 仅 EMA 码本支持该操作
            return 0  # 梯度模式跳过
        if int(self.step.item()) < warmup:  # 训练初期计数未稳定
            return 0  # 暂不重置
        x_flat = x.reshape(-1, self.code_dim)  # 展平为 (N,D)
        mean_count = self.ema_count.mean().clamp(min=self.eps)  # 平均命中计数
        dead_mask = self.ema_count < threshold * mean_count  # 死码掩码
        num_dead = int(dead_mask.sum().item())  # 死码数量
        if num_dead == 0:  # 没有死码
            return 0  # 提前返回
        pick = torch.randint(0, x_flat.size(0), (num_dead,), device=x_flat.device)  # 随机抽样编码向量
        fresh = x_flat[pick]  # (num_dead,D)
        self.codebook[dead_mask] = fresh  # 替换码本
        self.ema_sum[dead_mask] = fresh  # 重置向量和
        self.ema_count[dead_mask] = 1.0  # 重置计数
        self.dead_resets += num_dead  # 累计重置数
        return num_dead  # 返回重置数量

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 量化前向
        shape = x.shape  # 记录输入形状
        indices, _ = nearest_code(x, self.codebook)  # 最近邻索引
        quantized = self.codebook[indices].view(shape)  # 查表恢复形状
        if self.use_ema and self.training:  # 仅训练时更新 EMA
            self._ema_update(x.reshape(-1, self.code_dim), indices)  # 更新码本
            if self.reset_dead and int(self.step.item()) % 20 == 0:  # 周期性检查死码
                self.reset_dead_codes(x.reshape(-1, self.code_dim))  # 替换死码
        codebook_loss = F.mse_loss(quantized, x.detach())  # 码本朝编码器输出靠近
        commitment_loss = F.mse_loss(quantized.detach(), x)  # 编码器朝码本靠近
        self.last_codebook_loss = float(codebook_loss.item())  # 记录码本损失
        if self.use_ema:  # EMA 模式
            vq_loss = self.commitment * commitment_loss  # 只保留 commitment 损失
        else:  # 梯度模式
            vq_loss = codebook_loss + self.commitment * commitment_loss  # 两项相加
        quantized_ste = x + (quantized - x).detach()  # STE：前向离散、反向恒等
        return quantized_ste, indices, vq_loss  # 返回量化结果、索引与损失


class VQAutoEncoder(nn.Module):  # 小卷积 VQ 自编码器
    """16x16 图像 -> 4x4 code 网格 -> 16x16 重建。"""  # 类说明

    def __init__(self, num_codes: int = 64, code_dim: int = 64, base: int = 32, use_ema: bool = False, reset_dead: bool = False) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.encoder = nn.Sequential(  # 下采样编码器
            nn.Conv2d(3, base, 4, stride=2, padding=1),  # 16x16 -> 8x8
            nn.GELU(),  # 非线性
            nn.Conv2d(base, base * 2, 4, stride=2, padding=1),  # 8x8 -> 4x4
            nn.GELU(),  # 非线性
            nn.Conv2d(base * 2, code_dim, 1),  # 4x4x64
        )  # 结束编码器
        self.quantizer = VectorQuantizer(num_codes=num_codes, code_dim=code_dim, use_ema=use_ema, reset_dead=reset_dead)  # 向量量化器
        self.decoder = nn.Sequential(  # 上采样解码器
            nn.ConvTranspose2d(code_dim, base * 2, 4, stride=2, padding=1),  # 4x4 -> 8x8
            nn.GELU(),  # 非线性
            nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1),  # 8x8 -> 16x16
            nn.GELU(),  # 非线性
            nn.Conv2d(base, 3, 3, padding=1),  # 输出 3 通道
        )  # 结束解码器

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:  # 编码-量化-解码
        z = self.encoder(x)  # (B,64,4,4)
        z_q, indices, vq_loss = self.quantizer(z)  # 量化
        recon = self.decoder(z_q)  # (B,3,16,16)
        return {"recon": recon, "indices": indices, "vq_loss": vq_loss, "z": z}  # 返回中间量


@torch.no_grad()  # 仅做推理
def encode_codes(model: VQAutoEncoder, images: torch.Tensor, batch_size: int = 128) -> torch.Tensor:  # 编码为 code 网格
    """把图像编码并量化为扁平 code 序列 (N,H*W)。"""  # 函数说明
    model.eval()  # 切到评估模式
    chunks = []  # 收集每批 code
    for start in range(0, images.size(0), batch_size):  # 分批推理
        batch = images[start:start + batch_size]  # 当前 batch
        codes = model.quantizer(model.encoder(batch))[1]  # 量化索引
        chunks.append(codes.reshape(batch.size(0), -1))  # 展平为 (B,H*W)
    return torch.cat(chunks, dim=0)  # 拼成 (N,H*W)


class CodeLM(nn.Module):  # 离散 code 的因果预测器
    """token embedding + 因果 Transformer，预测下一个 code。"""  # 类说明

    def __init__(self, num_codes: int = 64, seq_len: int = 16, dim: int = 64, layers: int = 2, heads: int = 4) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.token = nn.Embedding(num_codes, dim)  # code 嵌入
        self.pos = nn.Embedding(seq_len, dim)  # 位置嵌入
        block = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * 2, dropout=0.0, batch_first=True, norm_first=True)  # 一个编码层
        self.encoder = nn.TransformerEncoder(block, num_layers=layers, enable_nested_tensor=False)  # 堆叠编码层
        self.norm = nn.LayerNorm(dim)  # 输出归一化
        self.head = nn.Linear(dim, num_codes)  # 输出词表 logits

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # (B,T) -> (B,T,V)
        _, t = tokens.shape  # 输入形状
        positions = torch.arange(t, device=tokens.device).unsqueeze(0)  # (1,T)
        h = self.token(tokens) + self.pos(positions)  # (B,T,dim)
        causal = torch.triu(torch.ones(t, t, device=tokens.device, dtype=torch.bool), diagonal=1)  # 上三角为 True 的屏蔽
        h = self.encoder(h, mask=causal)  # 因果自注意力
        return self.head(self.norm(h))  # logits (B,T,V)


def bigram_baseline(train_codes: torch.Tensor, test_codes: torch.Tensor, num_codes: int) -> tuple[float, float]:  # 统计式 bigram 基线
    """用训练集转移计数（拉普拉斯平滑）预测下一个 code。"""  # 函数说明
    counts = torch.zeros(num_codes, num_codes)  # 转移计数矩阵
    for prev, nxt in zip(train_codes[:, :-1].reshape(-1).tolist(), train_codes[:, 1:].reshape(-1).tolist()):  # 遍历所有转移
        counts[prev, nxt] += 1  # 累加计数
    probs = (counts + 1.0) / (counts.sum(dim=1, keepdim=True) + num_codes)  # 拉普拉斯平滑
    log_probs = torch.log(probs)  # 对数概率
    prev = test_codes[:, :-1].reshape(-1)  # 测试状态
    target = test_codes[:, 1:].reshape(-1)  # 测试目标
    nll = -log_probs[prev, target].mean().item()  # 平均负对数似然
    accuracy = (probs.argmax(dim=1)[prev] == target).float().mean().item()  # 贪心预测精度
    return accuracy, nll  # 返回精度与 loss


def total_params(model: nn.Module) -> int:  # 统计参数量
    return sum(p.numel() for p in model.parameters())  # 累加可训练参数
