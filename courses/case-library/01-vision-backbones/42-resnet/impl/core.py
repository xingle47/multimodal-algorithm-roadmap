"""A tiny residual CNN for the ResNet lesson.

The point is the residual block, not ImageNet-scale reproduction:
a 3x3 convolution stem + three residual stages + global average pooling.
"""

from __future__ import annotations  # 延迟解析类型注解，便于写出更紧凑的类型提示
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn，使用 Conv2d/BatchNorm2d/ReLU 等层


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:  # 3x3 卷积的小工厂函数
    return nn.Conv2d(  # 返回一个二维卷积层
        in_channels,  # 输入通道数
        out_channels,  # 输出通道数
        kernel_size=3,  # 3x3 卷积核
        stride=stride,  # 步幅，用于下采样
        padding=1,  # 保持 H/W 尺寸不变（stride=1 时）
        bias=False,  # 后面接 BatchNorm，卷积层不需要 bias
    )  # 结束 Conv2d


class BasicBlock(nn.Module):  # 两层卷积的残差块
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:  # 初始化残差块
        super().__init__()  # 调用 nn.Module 的构造函数
        self.conv1 = conv3x3(in_channels, out_channels, stride=stride)  # 第一个 3x3 卷积；可以改变分辨率和通道
        self.bn1 = nn.BatchNorm2d(out_channels)  # 批归一化，稳定训练；在通道维上统计
        self.relu = nn.ReLU(inplace=True)  # inplace=True 会直接改写输入，省一点显存
        self.conv2 = conv3x3(out_channels, out_channels, stride=1)  # 第二个 3x3 卷积，特征图尺寸保持不变
        self.bn2 = nn.BatchNorm2d(out_channels)  # 第二个 BN
        if stride != 1 or in_channels != out_channels:  # 如果分辨率或通道数变了，恒等映射不再适配
            self.shortcut = nn.Sequential(  # 用 1x1 卷积 + BN 对齐短接分支的形状
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),  # 不改变空间位置，只匹配通道/步幅
                nn.BatchNorm2d(out_channels),  # 短接分支也做 BN，和主分支数值范围匹配
            )  # 结束 Sequential
        else:  # 形状完全一致时
            self.shortcut = nn.Identity()  # Identity 返回输入本身，表示真正的恒等映射

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C_in, H, W)
        identity = self.shortcut(x)  # 先保存短接分支 x，稍后与主分支相加
        out = self.relu(self.bn1(self.conv1(x)))  # 主分支：Conv -> BN -> ReLU
        out = self.bn2(self.conv2(out))  # 主分支第二层：Conv -> BN；这一层之后先不加 ReLU
        out = out + identity  # 残差连接：把原输入（或对齐后的短接）加到主分支输出上
        return self.relu(out)  # 相加后做 ReLU，符合 ResNet 的基本块

    # 这是 ResNet 的核心：让网络学习“在 identity 上还差多少”，而不是从零学一个完整映射。


class MiniResNet(nn.Module):  # 适合 CIFAR-10 小图的教学 ResNet
    def __init__(self, num_classes: int = 10, base_channels: int = 32) -> None:  # 构造网络
        super().__init__()  # 初始化 nn.Module
        self.stem = nn.Sequential(  # stem：入口卷积，把 3 通道图像变成 base_channels 维特征
            conv3x3(3, base_channels),  # 3x3 卷积，输入 RGB，输出 base_channels 通道
            nn.BatchNorm2d(base_channels),  # BN
            nn.ReLU(inplace=True),  # ReLU
        )  # 结束 stem
        self.layer1 = BasicBlock(base_channels, base_channels, stride=1)  # 第一阶段：32x32，通道不变
        self.layer2 = BasicBlock(base_channels, base_channels * 2, stride=2)  # 第二阶段：下采样到 16x16，通道翻倍
        self.layer3 = BasicBlock(base_channels * 2, base_channels * 4, stride=2)  # 第三阶段：下采样到 8x8，通道再翻倍
        self.pool = nn.AdaptiveAvgPool2d((1, 1))  # 全局平均池化：无论 H/W 多大，都变成 1x1；对最后通道求平均
        self.fc = nn.Linear(base_channels * 4, num_classes)  # 最后的分类线性层：通道数 -> 类别数

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 3, 32, 32)
        x = self.stem(x)  # (B, 32, 32, 32)
        x = self.layer1(x)  # (B, 32, 32, 32)
        x = self.layer2(x)  # (B, 64, 16, 16)
        x = self.layer3(x)  # (B, 128, 8, 8)
        x = self.pool(x)  # (B, 128, 1, 1)
        x = torch.flatten(x, 1)  # 只保留 batch 维，拉平成 (B, 128)；flatten 的 start_dim=1 保留 batch
        return self.fc(x)  # 输出 (B, num_classes) 的未归一化 logits
