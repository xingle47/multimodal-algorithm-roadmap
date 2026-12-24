# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""视频时序建模机制实验：tubelet 嵌入、时空注意力与 tube masking MAE。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import math  # 正弦位置编码用到 log/exp
import torch  # 导入 PyTorch
from torch import nn  # 导入网络模块
import torch.nn.functional as F  # 导入函数式接口

T_FRAMES = 6  # 合成视频帧数
IMG_SIZE = 16  # 帧分辨率
SQUARE_SIZE = 3  # 小方块边长
NUM_DIRS = 4  # 运动方向数
NUM_SPEEDS = 2  # 速度档数
NUM_CLASSES = NUM_DIRS * NUM_SPEEDS  # 动作类别数
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))  # 右、左、下、上
SPEEDS = (1, 2)  # 每帧像素位移
KT = 2  # tubelet 时间核
PS = 4  # 空间 patch 边长
TG = T_FRAMES // KT  # 时间 token 数
GH = IMG_SIZE // PS  # 空间 patch 行数
P_PATCH = GH * GH  # 每时间组空间 patch 数
PATCH_DIM = KT * PS * PS  # 每个 tubelet 的像素数


def make_video_dataset(samples_per_class: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:  # 生成移动小方块视频
    """返回视频 (N,1,T,H,W) 与方向×速度类别 (N,)。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定随机生成器
    videos = []  # 视频缓存
    labels = []  # 标签缓存
    max_start = IMG_SIZE - SQUARE_SIZE  # 起点最大值
    for cls in range(NUM_CLASSES):  # 遍历类别
        direction = DIRECTIONS[cls // NUM_SPEEDS]  # 该类运动方向
        speed = SPEEDS[cls % NUM_SPEEDS]  # 该类速度
        travel = speed * (T_FRAMES - 1)  # 整段位移(像素)
        for _ in range(samples_per_class):  # 逐样本
            video = torch.zeros(T_FRAMES, IMG_SIZE, IMG_SIZE)  # (T,H,W) 空白视频
            horizontal = direction[0] != 0  # 是否水平运动
            low = travel if (direction[0] < 0 or direction[1] < 0) else 0  # 沿运动轴起点下界
            high = max_start - (travel if (direction[0] > 0 or direction[1] > 0) else 0)  # 沿运动轴起点上界
            along = int(torch.randint(low, high + 1, (1,), generator=generator).item())  # 沿运动轴随机起点
            perp = int(torch.randint(0, max_start + 1, (1,), generator=generator).item())  # 垂直轴随机起点
            for t in range(T_FRAMES):  # 逐帧绘制
                if horizontal:  # 水平运动
                    x0 = along + direction[0] * speed * t  # 当前 x 起点
                    y0 = perp  # 当前 y 起点
                else:  # 垂直运动
                    x0 = perp  # 当前 x 起点
                    y0 = along + direction[1] * speed * t  # 当前 y 起点
                video[t, y0:y0 + SQUARE_SIZE, x0:x0 + SQUARE_SIZE] = 1.0  # 画小方块
            video = video + 0.15 * torch.randn(video.shape, generator=generator)  # 加性高斯噪声
            videos.append(video.unsqueeze(0))  # (1,T,H,W)
            labels.append(cls)  # 记录类别
    return torch.stack(videos, dim=0), torch.tensor(labels, dtype=torch.long)  # 返回视频与标签


def sinusoidal_positions(length: int, dim: int, device: torch.device) -> torch.Tensor:  # 正弦时间位置编码
    """返回 (length,dim) 的 sin/cos 位置编码。"""  # 函数说明
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)  # (L,1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))  # (D/2,)
    pe = torch.zeros(length, dim, device=device)  # (L,D)
    pe[:, 0::2] = torch.sin(position * div)  # 偶数列 sin
    pe[:, 1::2] = torch.cos(position * div)  # 奇数列 cos
    return pe  # (L,D)


class AttentionBlock(nn.Module):  # 带残差的 Transformer 块
    """多头自注意力 + 前馈网络，输入输出均为 (B,N,D)。"""  # 类说明
    def __init__(self, dim: int, heads: int = 4, mlp_ratio: int = 2) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.norm1 = nn.LayerNorm(dim)  # 注意力前归一化
        self.qkv = nn.Linear(dim, dim * 3)  # Q/K/V 联合投影
        self.proj = nn.Linear(dim, dim)  # 输出投影
        self.heads = heads  # 注意力头数
        self.scale = (dim // heads) ** -0.5  # 缩放因子
        self.norm2 = nn.LayerNorm(dim)  # 前馈前归一化
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))  # 前馈网络

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        batch, num_tokens, dim = x.shape  # 取形状
        h = self.norm1(x)  # (B,N,D)
        qkv = self.qkv(h).reshape(batch, num_tokens, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)  # (3,B,H,N,Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 拆成 Q/K/V
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B,H,N,N)
        attn = attn.softmax(dim=-1)  # 注意力权重
        out = (attn @ v).transpose(1, 2).reshape(batch, num_tokens, dim)  # (B,N,D)
        x = x + self.proj(out)  # 注意力残差
        x = x + self.mlp(self.norm2(x))  # 前馈残差
        return x  # (B,N,D)


def add_st_positions(tokens: torch.Tensor, spatial: torch.Tensor, temporal: torch.Tensor) -> torch.Tensor:  # 加时空位置编码
    """tokens (B,TG*P,D) 重塑为 (B,TG,P,D) 后加空间与时间位置编码。"""  # 函数说明
    x = tokens.reshape(tokens.size(0), TG, P_PATCH, tokens.size(-1))  # (B,TG,P,D)
    x = x + spatial[None, None] + temporal[None, :, None]  # 广播加位置
    return x  # (B,TG,P,D)


class FrameAverageClassifier(nn.Module):  # 帧平均基线
    """逐帧 2D patch 嵌入，对时间维取平均后线性分类。"""  # 类说明
    def __init__(self, dim: int = 32, num_classes: int = NUM_CLASSES) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.patch = nn.Conv2d(1, dim, kernel_size=PS, stride=PS)  # 逐帧 2D patch 嵌入
        self.spatial = nn.Parameter(torch.zeros(P_PATCH, dim))  # 空间位置嵌入
        self.register_buffer("temporal", sinusoidal_positions(T_FRAMES, dim, torch.device("cpu")))  # 时间位置编码
        self.head = nn.Linear(P_PATCH * dim, num_classes)  # 分类头

    def forward(self, video: torch.Tensor) -> torch.Tensor:  # 前向
        batch, _, frames, height, width = video.shape  # 取维度
        x = self.patch(video.reshape(batch * frames, 1, height, width))  # (B*T,D,gh,gw)
        x = x.flatten(2).transpose(1, 2).reshape(batch, frames, P_PATCH, -1)  # (B,T,P,D)
        x = x + self.spatial[None, None] + self.temporal[None, :, None]  # 加空间/时间位置编码
        x = x.mean(dim=1)  # (B,P,D) 帧平均
        return self.head(x.flatten(1))  # (B,num_classes)


class TemporalConvClassifier(nn.Module):  # 时间卷积基线
    """逐帧 2D patch 嵌入，沿时间做 1D 卷积后全局平均池化。"""  # 类说明
    def __init__(self, dim: int = 32, num_classes: int = NUM_CLASSES) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.patch = nn.Conv2d(1, dim, kernel_size=PS, stride=PS)  # 逐帧 2D patch 嵌入
        self.spatial = nn.Parameter(torch.zeros(P_PATCH, dim))  # 空间位置嵌入
        self.register_buffer("temporal", sinusoidal_positions(T_FRAMES, dim, torch.device("cpu")))  # 时间位置编码
        self.temporal_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1)  # 时间维卷积
        self.head = nn.Linear(P_PATCH * dim, num_classes)  # 分类头

    def forward(self, video: torch.Tensor) -> torch.Tensor:  # 前向
        batch, _, frames, height, width = video.shape  # 取维度
        x = self.patch(video.reshape(batch * frames, 1, height, width))  # (B*T,D,gh,gw)
        x = x.flatten(2).transpose(1, 2).reshape(batch, frames, P_PATCH, -1)  # (B,T,P,D)
        x = x + self.spatial[None, None] + self.temporal[None, :, None]  # 加空间/时间位置编码
        x = x.permute(0, 2, 3, 1).reshape(batch * P_PATCH, -1, frames)  # (B*P,D,T)
        x = F.gelu(self.temporal_conv(x))  # (B*P,D,T) 时间卷积
        x = x.reshape(batch, P_PATCH, -1, frames).mean(dim=-1)  # (B,P,D) 时间平均
        return self.head(x.flatten(1))  # (B,num_classes)


class JointAttentionClassifier(nn.Module):  # joint space-time attention
    """tubelet 嵌入后对全部时空 token 做联合自注意力。"""  # 类说明
    def __init__(self, dim: int = 32, num_classes: int = NUM_CLASSES) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.tubelet = nn.Conv3d(1, dim, kernel_size=(KT, PS, PS), stride=(KT, PS, PS))  # 3D tubelet 嵌入
        self.spatial = nn.Parameter(torch.zeros(P_PATCH, dim))  # 空间位置嵌入
        self.register_buffer("temporal", sinusoidal_positions(TG, dim, torch.device("cpu")))  # 时间位置编码
        self.blocks = nn.Sequential(AttentionBlock(dim), AttentionBlock(dim))  # 两层联合注意力
        self.head = nn.Linear(dim, num_classes)  # 分类头

    def forward(self, video: torch.Tensor) -> torch.Tensor:  # 前向
        x = self.tubelet(video).flatten(2).transpose(1, 2)  # (B,TG*P,D)
        x = add_st_positions(x, self.spatial, self.temporal).flatten(1, 2)  # (B,TG*P,D)
        x = self.blocks(x)  # (B,N,D) 联合时空注意力
        return self.head(x.mean(dim=1))  # (B,num_classes)


class DividedAttentionClassifier(nn.Module):  # divided space-time attention
    """先按时间轴做注意力，再按空间轴做注意力（ViViT 式分解）。"""  # 类说明
    def __init__(self, dim: int = 32, num_classes: int = NUM_CLASSES) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.tubelet = nn.Conv3d(1, dim, kernel_size=(KT, PS, PS), stride=(KT, PS, PS))  # 3D tubelet 嵌入
        self.spatial = nn.Parameter(torch.zeros(P_PATCH, dim))  # 空间位置嵌入
        self.register_buffer("temporal", sinusoidal_positions(TG, dim, torch.device("cpu")))  # 时间位置编码
        self.temporal_attn = AttentionBlock(dim)  # 时间注意力
        self.spatial_attn = AttentionBlock(dim)  # 空间注意力
        self.head = nn.Linear(dim, num_classes)  # 分类头

    def forward(self, video: torch.Tensor) -> torch.Tensor:  # 前向
        x = self.tubelet(video).flatten(2).transpose(1, 2)  # (B,TG*P,D)
        x = add_st_positions(x, self.spatial, self.temporal)  # (B,TG,P,D)
        batch, time_groups, patches, dim = x.shape  # 取维度
        x = x.permute(0, 2, 1, 3).reshape(batch * patches, time_groups, dim)  # (B*P,TG,D)
        x = self.temporal_attn(x).reshape(batch, patches, time_groups, dim).permute(0, 2, 1, 3)  # (B,TG,P,D)
        x = self.spatial_attn(x.reshape(batch * time_groups, patches, dim)).reshape(batch, time_groups, patches, dim)  # (B,TG,P,D)
        return self.head(x.mean(dim=(1, 2)))  # (B,num_classes)


def patchify(video: torch.Tensor) -> torch.Tensor:  # 视频切分为 tubelet
    """返回 (B,TG*P,PATCH_DIM) 的 tubelet 像素块。"""  # 函数说明
    batch, channels, frames, height, width = video.shape  # 取维度
    x = video.reshape(batch, channels, frames // KT, KT, height // PS, PS, width // PS, PS)  # (B,C,TG,kt,gh,ps,gw,ps)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7)  # (B,TG,gh,gw,C,kt,ps,ps)
    return x.reshape(batch, TG * P_PATCH, channels * KT * PS * PS)  # (B,N,patch_dim)


class MaskedAutoencoder(nn.Module):  # 简化 VideoMAE
    """tube masking 后只编码可见 token，解码器在完整序列上重建被 mask 的像素块。"""  # 类说明
    def __init__(self, dim: int = 32) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.patch_embed = nn.Linear(PATCH_DIM, dim)  # 像素块嵌入
        self.spatial = nn.Parameter(torch.zeros(P_PATCH, dim))  # 空间位置嵌入
        self.register_buffer("temporal", sinusoidal_positions(TG, dim, torch.device("cpu")))  # 时间位置编码
        self.mask_token = nn.Parameter(torch.zeros(dim))  # 可学习 mask token
        self.encoder = nn.Sequential(AttentionBlock(dim), AttentionBlock(dim))  # 只处理可见 token 的编码器
        self.decoder = AttentionBlock(dim)  # 解码器
        self.head = nn.Linear(dim, PATCH_DIM)  # 重建像素块

    def forward(self, video: torch.Tensor, mask_ratio: float, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # 前向
        batch = video.size(0)  # 批大小
        patches = patchify(video)  # (B,N,patch_dim)
        pos = (self.spatial[None] + self.temporal[:, None]).reshape(TG * P_PATCH, -1)  # (N,D)
        scores = torch.rand(batch, P_PATCH, generator=generator, device=video.device)  # 每个空间 tube 的随机分数
        keep_tubes = max(1, int(round(P_PATCH * (1.0 - mask_ratio))))  # 保留的 tube 数
        keep_index = scores.topk(keep_tubes, dim=1).indices  # (B,keep) 最高分的 tube
        tube_mask = torch.zeros(batch, P_PATCH, dtype=torch.bool, device=video.device)  # (B,P)
        tube_mask.scatter_(1, keep_index, True)  # 标记可见 tube
        token_mask = tube_mask.unsqueeze(1).expand(batch, TG, P_PATCH).reshape(batch, TG * P_PATCH)  # (B,N) 同一 tube 跨时间同 mask
        visible = patches[token_mask].reshape(batch, keep_tubes * TG, -1)  # (B,K,patch_dim)
        pos_full = pos[None].expand(batch, -1, -1)  # (B,N,D)
        visible_tokens = self.patch_embed(visible) + pos_full[token_mask].reshape(batch, keep_tubes * TG, -1)  # (B,K,D)
        encoded = self.encoder(visible_tokens)  # (B,K,D)
        decoded = self.mask_token.expand(batch, TG * P_PATCH, -1).clone()  # (B,N,D) 填 mask token
        decoded[token_mask] = encoded.reshape(-1, encoded.size(-1))  # 可见位置写回编码
        recon = self.head(self.decoder(decoded + pos_full))  # (B,N,patch_dim)
        loss = F.mse_loss(recon[~token_mask], patches[~token_mask])  # 只计算 masked token 的重建损失
        return loss, recon  # 返回重建损失与重建结果

    @torch.no_grad()  # 特征提取不记录梯度
    def features(self, video: torch.Tensor) -> torch.Tensor:  # 提取整段视频特征
        """不 mask，编码全部 tubelet 后时间-空间平均池化，返回 (B,D)。"""  # 函数说明
        patches = patchify(video)  # (B,N,patch_dim)
        pos = (self.spatial[None] + self.temporal[:, None]).reshape(TG * P_PATCH, -1)  # (N,D)
        x = self.patch_embed(patches) + pos[None]  # (B,N,D)
        x = self.encoder(x)  # (B,N,D)
        return x.mean(dim=1)  # (B,D)


def masked_recon_mse(model: MaskedAutoencoder, videos: torch.Tensor, mask_ratio: float, seed: int = 1234, batches: int = 4, batch_size: int = 32) -> float:  # 评估 masked 重建 MSE
    """固定 mask 随机种子，在若干 batch 上平均 masked token 重建 MSE。"""  # 函数说明
    generator = torch.Generator(device=videos.device).manual_seed(seed)  # 设备上的生成器
    total = 0.0  # 加权累计
    count = 0  # 样本计数
    with torch.no_grad():  # 评估不记录梯度
        for _ in range(batches):  # 多次 batch
            index = torch.randint(0, videos.size(0), (batch_size,), device=videos.device)  # 随机 batch
            loss, _ = model(videos[index], mask_ratio, generator)  # 计算 masked 重建损失
            total += loss.item() * batch_size  # 累加
            count += batch_size  # 累加计数
    return total / count  # 平均重建 MSE


def linear_probe_accuracy(train_features: torch.Tensor, train_labels: torch.Tensor, test_features: torch.Tensor, test_labels: torch.Tensor, num_classes: int = NUM_CLASSES, steps: int = 250, lr: float = 0.05) -> float:  # 冻结特征线性探针
    """在冻结特征上训练线性分类器，返回测试准确率。"""  # 函数说明
    probe = nn.Linear(train_features.size(1), num_classes).to(train_features.device)  # 线性头
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)  # 优化器
    for _ in range(steps):  # 全批训练
        loss = F.cross_entropy(probe(train_features), train_labels)  # 交叉熵
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
    with torch.no_grad():  # 评估不记录梯度
        pred = probe(test_features).argmax(dim=1)  # 预测类别
    return (pred == test_labels).float().mean().item()  # 返回准确率
