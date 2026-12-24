# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""视觉自监督最小机制：两视图增强、NT-Xent/InfoNCE、线性 probe 与 MAE patch 重建。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 神经网络模块
import torch.nn.functional as F  # 函数式接口


def augment(  # 单视图随机增强
    images: torch.Tensor,  # (B,3,H,W)，取值 [0,1]
    size: int = 32,  # 裁剪后尺寸
    pad: int = 4,  # 反射填充
    generator: torch.Generator | None = None,  # 随机数生成器
) -> torch.Tensor:  # 返回增强后的图像
    padded = F.pad(images, (pad, pad, pad, pad), mode="reflect")  # (B,3,H+2p,W+2p)
    offsets = torch.randint(0, 2 * pad + 1, (images.size(0), 2), generator=generator, device=images.device)  # 每图随机左上角
    rows = torch.arange(size, device=images.device).unsqueeze(0) + offsets[:, 0:1]  # (B,size) 行下标
    cols = torch.arange(size, device=images.device).unsqueeze(0) + offsets[:, 1:2]  # (B,size) 列下标
    row_index = rows[:, None, :, None].expand(-1, images.size(1), -1, padded.size(3))  # (B,C,size,Wpad)
    row_gathered = padded.gather(2, row_index)  # (B,C,size,Wpad)
    col_index = cols[:, None, None, :].expand(-1, images.size(1), size, -1)  # (B,C,size,size)
    cropped = row_gathered.gather(3, col_index)  # (B,C,size,size)
    flip_mask = torch.rand(images.size(0), generator=generator, device=images.device) < 0.5  # 50% 概率翻转
    cropped = torch.where(flip_mask[:, None, None, None], cropped.flip(-1), cropped)  # 水平翻转
    brightness = 0.8 + 0.4 * torch.rand(images.size(0), 1, 1, 1, generator=generator, device=images.device)  # 亮度系数
    contrast = 0.8 + 0.4 * torch.rand(images.size(0), 1, 1, 1, generator=generator, device=images.device)  # 对比度系数
    mean = cropped.mean(dim=(1, 2, 3), keepdim=True)  # 每图均值
    cropped = (cropped - mean) * contrast + mean  # 调整对比度
    cropped = cropped * brightness  # 调整亮度
    return cropped.clamp(0.0, 1.0)  # 截断到合法范围


def two_views(  # 同一批图像生成两个独立视图
    images: torch.Tensor,  # (B,3,H,W)
    size: int = 32,  # 裁剪尺寸
    pad: int = 4,  # 填充
    generator: torch.Generator | None = None,  # 随机数生成器
) -> tuple[torch.Tensor, torch.Tensor]:  # 返回 (view1, view2)
    view1 = augment(images, size=size, pad=pad, generator=generator)  # 第一个增强视图
    view2 = augment(images, size=size, pad=pad, generator=generator)  # 第二个增强视图
    return view1, view2  # 两个独立正样本


def nt_xent_loss(  # SimCLR 的对称 NT-Xent
    z1: torch.Tensor,  # (B,d) 第一个视图表示
    z2: torch.Tensor,  # (B,d) 第二个视图表示
    temperature: float = 0.2,  # 温度系数
) -> torch.Tensor:  # 返回标量 loss
    z = torch.cat([F.normalize(z1, dim=1), F.normalize(z2, dim=1)], dim=0)  # (2B,d) L2 归一化
    n = z.size(0)  # 2B
    logits = z @ z.t() / temperature  # (2B,2B) 余弦相似度
    self_mask = torch.eye(n, dtype=torch.bool, device=z.device)  # 对角线是自身
    logits = logits.masked_fill(self_mask, -1e9)  # 去掉自身项
    half = n // 2  # 视图数 B
    labels = torch.cat([torch.arange(half, n, device=z.device), torch.arange(0, half, device=z.device)])  # 正样本下标
    return F.cross_entropy(logits, labels)  # 交叉熵即 InfoNCE


def info_nce_loss(  # 单向 InfoNCE（query -> key）
    anchor: torch.Tensor,  # (B,d) query
    positive: torch.Tensor,  # (B,d) 对应正样本
    temperature: float = 0.2,  # 温度系数
) -> torch.Tensor:  # 返回标量 loss
    logits = F.normalize(anchor, dim=1) @ F.normalize(positive, dim=1).t() / temperature  # (B,B)
    labels = torch.arange(anchor.size(0), device=anchor.device)  # 对角线为正样本
    return F.cross_entropy(logits, labels)  # 交叉熵


class SmallCNN(nn.Module):  # 小型卷积编码器
    def __init__(self, width: int = 32) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.conv1 = nn.Conv2d(3, width, 3, stride=2, padding=1)  # 32->16
        self.bn1 = nn.BatchNorm2d(width)  # 归一化
        self.conv2 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)  # 16->8
        self.bn2 = nn.BatchNorm2d(width * 2)  # 归一化
        self.conv3 = nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1)  # 8->4
        self.bn3 = nn.BatchNorm2d(width * 4)  # 归一化
        self.feature_dim = width * 4  # 特征维度

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        x = F.relu(self.bn1(self.conv1(x)))  # (B,width,16,16)
        x = F.relu(self.bn2(self.conv2(x)))  # (B,width*2,8,8)
        x = F.relu(self.bn3(self.conv3(x)))  # (B,width*4,4,4)
        return x.mean(dim=(2, 3))  # 全局平均池化 (B,width*4)


class ProjectionHead(nn.Module):  # SimCLR 的非线性投影头
    def __init__(self, in_dim: int, out_dim: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 两层 MLP
            nn.Linear(in_dim, in_dim),  # 第一层
            nn.ReLU(),  # 激活
            nn.Linear(in_dim, out_dim),  # 输出投影
        )  # 结束 MLP

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 前向
        return self.net(x)  # (B,out_dim)


@torch.no_grad()  # 提取特征不需要梯度
def extract_features(  # 编码器批量提取特征
    encoder: SmallCNN,  # 编码器
    images: torch.Tensor,  # (N,3,32,32)
    batch_size: int = 256,  # 批大小
) -> torch.Tensor:  # 返回 (N,feature_dim)
    encoder.eval()  # 冻结 BN 统计
    features = []  # 收集各批特征
    for start in range(0, images.size(0), batch_size):  # 分批
        features.append(encoder(images[start:start + batch_size]))  # 当前批特征
    return torch.cat(features, dim=0)  # (N,feature_dim)


def fit_linear_probe(  # 冻结编码器后的线性 probe
    train_features: torch.Tensor,  # (N,d)
    train_labels: torch.Tensor,  # (N,)
    test_features: torch.Tensor,  # (M,d)
    test_labels: torch.Tensor,  # (M,)
    num_classes: int = 10,  # 类别数
    steps: int = 200,  # 训练步数
    lr: float = 0.05,  # 学习率
) -> tuple[float, float]:  # 返回 (train_acc, test_acc)
    probe = nn.Linear(train_features.size(1), num_classes).to(train_features.device)  # 线性分类头
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)  # Adam
    for _ in range(steps):  # 全批量训练
        logits = probe(train_features)  # (N,C)
        loss = F.cross_entropy(logits, train_labels)  # 交叉熵
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
    with torch.no_grad():  # 评估
        train_acc = (probe(train_features).argmax(dim=1) == train_labels).float().mean().item()  # 训练精度
        test_acc = (probe(test_features).argmax(dim=1) == test_labels).float().mean().item()  # 测试精度
    return train_acc, test_acc  # 返回两项精度


def patchify(images: torch.Tensor, patch_size: int = 8) -> torch.Tensor:  # 图像切成 patch 序列
    b, c, h, w = images.shape  # 原始形状
    grid_h = h // patch_size  # patch 行数
    grid_w = w // patch_size  # patch 列数
    patches = images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)  # (B,C,gh,gw,p,p)
    return patches.permute(0, 2, 3, 1, 4, 5).contiguous().view(b, grid_h * grid_w, c * patch_size * patch_size)  # (B,N,D)


def random_visible_indices(  # 每样本固定可见 patch 数的随机 mask
    batch: int,  # 批大小
    num_patches: int,  # patch 总数
    mask_ratio: float,  # 被 mask 的比例
    generator: torch.Generator | None = None,  # 随机数生成器
    device: torch.device | None = None,  # 设备
) -> tuple[torch.Tensor, torch.Tensor]:  # 返回 (visible_idx, mask)
    num_visible = max(1, int(round(num_patches * (1.0 - mask_ratio))))  # 可见 patch 数
    scores = torch.rand(batch, num_patches, generator=generator, device=device)  # 随机打分
    visible_idx = scores.topk(num_visible, dim=1).indices  # (B,num_visible)
    mask = torch.ones(batch, num_patches, dtype=torch.bool, device=device)  # True 表示被 mask
    mask.scatter_(1, visible_idx, False)  # 可见位置置 False
    return visible_idx, mask  # 返回索引与 mask


class PatchMAE(nn.Module):  # 最小 MAE：只编码可见 patch，重建被 mask 的 patch
    def __init__(self, patch_dim: int, num_patches: int, hidden: int = 128) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.encoder = nn.Linear(patch_dim, hidden)  # patch 编码器
        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden))  # 可学习 mask token
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden))  # patch 位置嵌入
        self.decoder = nn.Linear(hidden, patch_dim)  # 解码回像素

    def forward(  # 前向
        self,  # 实例
        patches: torch.Tensor,  # (B,N,D)
        visible_idx: torch.Tensor,  # (B,K) 可见 patch 下标
        mask: torch.Tensor,  # (B,N) True 为被 mask
    ) -> tuple[torch.Tensor, torch.Tensor]:  # 返回 (loss, reconstruction)
        b, n, d = patches.shape  # 形状
        visible_tokens = patches.gather(1, visible_idx.unsqueeze(-1).expand(-1, -1, d))  # (B,K,D) 只取可见
        encoded = F.gelu(self.encoder(visible_tokens))  # (B,K,H) 只编码可见 patch
        combined = self.mask_token.expand(b, n, -1).clone()  # (B,N,H) 全填 mask token
        combined = combined.scatter(1, visible_idx.unsqueeze(-1).expand(-1, -1, encoded.size(-1)), encoded)  # 写回可见特征
        context = encoded.mean(dim=1, keepdim=True)  # (B,1,H) 可见 patch 的全局上下文
        combined = combined + context  # 广播上下文，让可见信息影响被 mask 位置
        combined = combined + self.pos_embed[:, :n]  # 加位置嵌入
        reconstruction = self.decoder(combined)  # (B,N,D)
        loss = F.mse_loss(reconstruction[mask], patches[mask])  # 只对被 mask patch 计算重建误差
        return loss, reconstruction  # 返回损失与重建
