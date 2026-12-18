"""A small Swin-style Transformer with shifted-window attention.

This is a teaching implementation for 32x32 images:
- patch embedding gives an 8x8 feature map;
- stage 1 uses 4x4 windows (two blocks, second shifted);
- patch merging gives a 4x4 feature map;
- stage 2 uses 2x2 windows (two blocks, second shifted).
"""

from __future__ import annotations  # 延迟类型注解
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 模块


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:  # 把 (B,H,W,C) 切成不重叠窗口
    B, H, W, C = x.shape  # 解包形状
    assert H % window_size == 0 and W % window_size == 0, "H/W 必须能被 window_size 整除"  # 保证能在两个方向完整切窗
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)  # 把 H/W 维各拆成 (窗口数, 窗口内坐标)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()  # 把窗口数维度放到前面，窗口内 H/W 放到中间
    return x.view(-1, window_size * window_size, C)  # 输出 (B*nW, N, C)，N=w*w


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:  # 把窗口还原成 (B,H,W,C)
    nW = (H // window_size) * (W // window_size)  # 每张图的窗口数
    B = windows.shape[0] // nW  # 从总窗口数反推出 batch 大小
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)  # (B,nH,nW,w,w,C)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()  # 恢复 H/W 的空间顺序
    return x.view(B, H, W, -1)  # (B,H,W,C)


class WindowAttention(nn.Module):  # 窗口内的多头自注意力，带相对位置偏置
    def __init__(self, dim: int, num_heads: int, window_size: int) -> None:  # 初始化一个窗口注意力层
        super().__init__()  # 初始化 nn.Module
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"  # 保证头维度是整数
        self.dim = dim  # 输入/输出宽度
        self.num_heads = num_heads  # 头数
        self.head_dim = dim // num_heads  # 每个头的维度
        self.scale = self.head_dim ** -0.5  # 缩放点积的缩放系数 1/sqrt(D)
        self.window_size = window_size  # 窗口边长
        self.qkv = nn.Linear(dim, dim * 3, bias=True)  # 一次线性投影生成 Q/K/V
        self.proj = nn.Linear(dim, dim)  # 多头拼接后的输出投影
        self.softmax = nn.Softmax(dim=-1)  # 在最后一维做 softmax

        coords_h = torch.arange(window_size)  # 窗口内行的坐标 0..w-1
        coords_w = torch.arange(window_size)  # 窗口内列的坐标 0..w-1
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # (2,w,w)，每个位置有 (行,列)
        coords_flat = coords.flatten(1)  # (2, N)，N=w*w
        relative = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2,N,N)，两两位置坐标差
        relative = relative.permute(1, 2, 0).contiguous()  # (N,N,2)，把坐标维放最后
        relative[:, :, 0] += window_size - 1  # 行差平移为非负
        relative[:, :, 1] += window_size - 1  # 列差平移为非负
        relative[:, :, 0] *= 2 * window_size - 1  # 行偏移乘宽度，二维索引压成一维
        relative_index = relative.sum(-1)  # (N,N) 的一维索引
        self.register_buffer("relative_index", relative_index, persistent=False)  # 固定常量，不写入 state_dict
        self.relative_bias = nn.Parameter(  # 可学习的相对位置偏置
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)  # 每个相对位置、每个头一个标量
        )  # 结束 Parameter

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:  # x: (nW*B, N, C)
        B_, N, C = x.shape  # 解包窗口数量和 token 数
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim)  # (B_,N,3,H,D)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3,B_,H,N,D)
        q, k, v = qkv[0], qkv[1], qkv[2]  # 分别取 Q/K/V
        q = q * self.scale  # 缩放 Q
        attn = q @ k.transpose(-2, -1)  # (B_,H,N,N) 相似度矩阵
        bias = self.relative_bias[self.relative_index.reshape(-1)]  # 查表得到 (N*N,H)
        bias = bias.reshape(N, N, self.num_heads).permute(2, 0, 1).unsqueeze(0)  # (1,H,N,N)
        attn = attn + bias  # 加相对位置偏置
        if mask is not None:  # 移位窗口需要屏蔽不同区域之间的注意力
            nW = mask.shape[0]  # mask 覆盖的窗口数
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)  # 广播 mask
            attn = attn.view(-1, self.num_heads, N, N)  # 展回 (nW*B,H,N,N)
        attn = self.softmax(attn)  # 归一化成权重
        out = attn @ v  # (B_,H,N,D)，按窗口内注意力聚合
        out = out.transpose(1, 2).reshape(B_, N, C)  # (B_,N,C)，合并头
        return self.proj(out)  # 输出投影


class SwinBlock(nn.Module):  # 一个窗口注意力 + MLP 的残差块
    def __init__(self, dim: int, num_heads: int, window_size: int, shift_size: int = 0, mlp_ratio: float = 2.0) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.dim = dim  # 通道数
        self.window_size = window_size  # 窗口边长
        self.shift_size = shift_size  # 循环移位量；0 表示不移动
        self.norm1 = nn.LayerNorm(dim)  # 注意力前归一化
        self.attn = WindowAttention(dim, num_heads, window_size)  # 窗口注意力
        self.norm2 = nn.LayerNorm(dim)  # MLP 前归一化
        hidden = int(dim * mlp_ratio)  # MLP 隐藏宽度
        self.mlp = nn.Sequential(  # 逐 token 前馈
            nn.Linear(dim, hidden),  # 升维
            nn.GELU(),  # 非线性
            nn.Linear(hidden, dim),  # 降回原宽度
        )  # 结束 MLP

    def compute_mask(self, H: int, W: int, device: torch.device) -> torch.Tensor:  # 计算移位窗口的注意力 mask
        img_mask = torch.zeros((1, H, W, 1), device=device)  # 给每个像素一个“区域标签”
        h_slices = (  # 把图像按窗口边界切成三段
            slice(0, -self.window_size),  # 上半部分完整窗口
            slice(-self.window_size, -self.shift_size),  # 中间不完整区域
            slice(-self.shift_size, None),  # 末尾区域
        )  # 结束 h_slices
        w_slices = (  # 列方向同理
            slice(0, -self.window_size),  # 左半部分完整窗口
            slice(-self.window_size, -self.shift_size),  # 中间不完整区域
            slice(-self.shift_size, None),  # 末尾区域
        )  # 结束 w_slices
        count = 0  # 区域编号
        for h in h_slices:  # 遍历行切片
            for w in w_slices:  # 遍历列切片
                img_mask[:, h, w, :] = count  # 同一小块像素赋同一个标签
                count += 1  # 下一块编号
        mask_windows = window_partition(img_mask, self.window_size)  # (nW,N,1)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)  # (nW,N)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)  # (nW,N,N)，不同区域差非零
        return attn_mask.masked_fill(attn_mask != 0, -100.0)  # 不同区域设为 -100，softmax 后近似 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,H,W,C)
        B, H, W, C = x.shape  # 解包形状
        shortcut = x  # 保存残差
        x = self.norm1(x)  # pre-norm
        if self.shift_size > 0:  # 是否启用 shifted window
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))  # 循环移位；torch.roll 会从另一侧卷回来
            mask = self.compute_mask(H, W, x.device)  # 计算对应的区域 mask
        else:  # 不移动时
            shifted = x  # 直接使用原特征
            mask = None  # 不需要 mask
        windows = window_partition(shifted, self.window_size)  # (nW*B,N,C)
        attn_windows = self.attn(windows, mask)  # 窗口内注意力
        attn_out = window_reverse(attn_windows, self.window_size, H, W)  # 还原成 (B,H,W,C)
        if self.shift_size > 0:  # 如果前面移动过，要移回去
            attn_out = torch.roll(attn_out, shifts=(self.shift_size, self.shift_size), dims=(1, 2))  # 反向循环移位
        x = shortcut + attn_out  # 注意力残差
        x = x + self.mlp(self.norm2(x))  # MLP 残差
        return x  # 输出形状保持 (B,H,W,C)


class PatchMerging(nn.Module):  # 2x2 相邻 token 合并，空间减半、通道翻倍
    def __init__(self, dim: int) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.norm = nn.LayerNorm(4 * dim)  # 拼接后是 4C，先归一化
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)  # 4C -> 2C 的线性降维

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,H,W,C)
        B, H, W, C = x.shape  # 解包
        assert H % 2 == 0 and W % 2 == 0, "PatchMerging 需要偶数 H/W"  # 2x2 切分要求
        x0 = x[:, 0::2, 0::2, :]  # 偶数行偶数列
        x1 = x[:, 1::2, 0::2, :]  # 奇数行偶数列
        x2 = x[:, 0::2, 1::2, :]  # 偶数行奇数列
        x3 = x[:, 1::2, 1::2, :]  # 奇数行奇数列
        x = torch.cat([x0, x1, x2, x3], dim=-1)  # (B,H/2,W/2,4C)
        x = self.norm(x)  # 归一化
        return self.reduction(x)  # (B,H/2,W/2,2C)


class PatchEmbed(nn.Module):  # 图像 patch 嵌入
    def __init__(self, patch_size: int = 4, dim: int = 48) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)  # 无重叠 patch 投影

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,3,32,32)
        x = self.proj(x)  # (B,C,8,8)
        return x.permute(0, 2, 3, 1)  # (B,8,8,C)，方便窗口切分


class MiniSwin(nn.Module):  # 两阶段 Mini Swin
    def __init__(self, num_classes: int = 10) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.patch_embed = PatchEmbed(patch_size=4, dim=48)  # 32x32 -> 8x8，C=48
        self.stage1 = nn.Sequential(  # 第一阶段：8x8，4x4 窗口
            SwinBlock(48, 3, window_size=4, shift_size=0),  # 第一个 block 不移动
            SwinBlock(48, 3, window_size=4, shift_size=2),  # 第二个 block 移动半个窗口
        )  # 结束 stage1
        self.merge = PatchMerging(48)  # 8x8,48 -> 4x4,96
        self.stage2 = nn.Sequential(  # 第二阶段：4x4，2x2 窗口
            SwinBlock(96, 6, window_size=2, shift_size=0),  # 不移动
            SwinBlock(96, 6, window_size=2, shift_size=1),  # 移动半个窗口
        )  # 结束 stage2
        self.norm = nn.LayerNorm(96)  # 输出归一化
        self.head = nn.Linear(96, num_classes)  # 分类头

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B,3,32,32)
        x = self.patch_embed(x)  # (B,8,8,48)
        x = self.stage1(x)  # (B,8,8,48)
        x = self.merge(x)  # (B,4,4,96)
        x = self.stage2(x)  # (B,4,4,96)
        x = x.mean(dim=(1, 2))  # 全局平均池化得到 (B,96)
        x = self.norm(x)  # 归一化
        return self.head(x)  # 输出 logits (B,10)
