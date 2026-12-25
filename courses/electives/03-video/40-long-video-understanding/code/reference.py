# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""长视频理解机制实验：视觉 token 压缩、token 预算对照与 streaming memory。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import math  # 注意力缩放
import torch  # 导入 PyTorch
from torch import nn  # 导入网络模块
import torch.nn.functional as F  # 导入函数式接口

T_FRAMES = 32  # 主实验视频帧数
T_LONG = 64  # streaming 实验视频帧数
IMG_SIZE = 8  # 帧分辨率
PATCH = 4  # 空间 patch 边长
PATCH_TOKENS = (IMG_SIZE // PATCH) ** 2  # 每帧 patch 数
NUM_SYMBOLS = 8  # 事件符号数
NUM_TASKS = 4  # 问题类型数
BUDGETS = (8, 16, 32)  # 视觉 token 预算
CHUNK = 8  # streaming 每块帧数
MEM_SLOTS = 8  # streaming memory 槽位数
PAD = NUM_SYMBOLS  # 问题参数 padding 下标

SYMBOLS = torch.tensor([  # (8,4,4) 八种 4x4 符号图案
    [[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],  # 全 1
    [[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]],  # 横条纹
    [[1, 0, 1, 0], [1, 0, 1, 0], [1, 0, 1, 0], [1, 0, 1, 0]],  # 竖条纹
    [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]],  # 棋盘
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],  # 主对角线
    [[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]],  # 副对角线
    [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],  # 两块角
    [[1, 1, 1, 1], [1, 0, 0, 1], [1, 0, 0, 1], [1, 1, 1, 1]],  # 边框
], dtype=torch.float32)  # 结束符号图案


def make_qa_dataset(num_samples: int, seed: int, num_frames: int = T_FRAMES) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # 生成合成长视频 QA 数据
    """返回视频 (N,T,H,W)、任务 (N,)、两个问题参数 (N,)、答案 (N,)。"""  # 函数说明
    generator = torch.Generator().manual_seed(seed)  # 固定随机生成器
    videos = torch.zeros(num_samples, num_frames, IMG_SIZE, IMG_SIZE)  # (N,T,H,W) 空白视频
    tasks = torch.zeros(num_samples, dtype=torch.long)  # 任务 id
    arg1 = torch.full((num_samples,), PAD, dtype=torch.long)  # 第一个问题参数，默认 padding
    arg2 = torch.full((num_samples,), PAD, dtype=torch.long)  # 第二个问题参数，默认 padding
    answers = torch.zeros(num_samples, dtype=torch.long)  # 答案符号
    for index in range(num_samples):  # 逐样本生成
        task = index % NUM_TASKS  # 四种任务均衡
        tasks[index] = task  # 记录任务
        if task == 0:  # needle：全片只有一个事件
            event_frames = torch.randperm(num_frames, generator=generator)[:1]  # 事件帧
            event_symbols = torch.randperm(NUM_SYMBOLS, generator=generator)[:1]  # 事件符号
            answer = int(event_symbols[0])  # 答案符号
        elif task in (1, 2):  # first / last：三个事件
            event_frames = torch.randperm(num_frames, generator=generator)[:3].sort().values  # 事件帧升序
            event_symbols = torch.randperm(NUM_SYMBOLS, generator=generator)[:3]  # 三个不同符号
            answer = int(event_symbols[0] if task == 1 else event_symbols[-1])  # 首/尾事件符号
        else:  # order：比较问题参数 A、B 谁先出现
            event_frames = torch.randperm(num_frames, generator=generator)[:3].sort().values  # 事件帧升序
            symbols = torch.randperm(NUM_SYMBOLS, generator=generator)[:3]  # A、B、C 三个符号
            slots = torch.randperm(3, generator=generator)  # A/B/C 占用的时间槽
            a_slot, b_slot, c_slot = int(slots[0]), int(slots[1]), int(slots[2])  # 三个槽位
            event_symbols = torch.zeros(3, dtype=torch.long)  # 各时间槽的符号
            event_symbols[a_slot] = symbols[0]  # 槽位放 A
            event_symbols[b_slot] = symbols[1]  # 槽位放 B
            event_symbols[c_slot] = symbols[2]  # 槽位放 C
            arg1[index] = symbols[0]  # 问题参数 A
            arg2[index] = symbols[1]  # 问题参数 B
            answer = int(symbols[0] if a_slot < b_slot else symbols[1])  # 较早出现的符号
        for frame, symbol in zip(event_frames.tolist(), event_symbols.tolist()):  # 逐事件绘制
            videos[index, frame, 0:PATCH, 0:PATCH] = SYMBOLS[symbol]  # 左上角 4x4 放符号
        answers[index] = answer  # 记录答案
    return videos, tasks, arg1, arg2, answers  # 返回视频、任务、参数、答案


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


class FrameEncoder(nn.Module):  # 逐帧 patch 编码器
    """8x8 单通道帧经 4x4 卷积得到 2x2=4 个 patch token。"""  # 类说明
    def __init__(self, dim: int = 32) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.conv = nn.Conv2d(1, dim, kernel_size=PATCH, stride=PATCH)  # 逐帧 2D patch 嵌入

    def forward(self, video: torch.Tensor) -> torch.Tensor:  # 前向
        batch, frames, height, width = video.shape  # 取维度
        x = self.conv(video.reshape(batch * frames, 1, height, width))  # (B*T,D,gh,gw)
        x = x.flatten(2).transpose(1, 2).reshape(batch, frames, PATCH_TOKENS, -1)  # (B,T,P,D)
        return x  # (B,T,P,D)


def uniform_tokens(tokens: torch.Tensor, budget: int) -> torch.Tensor:  # 均匀帧采样
    """从 T 帧均匀取 budget//P 帧，每帧保留 P 个 patch token，返回 (B,budget,D)。"""  # 函数说明
    batch, frames, patches, dim = tokens.shape  # 取维度
    num_frames = budget // patches  # 需要采样的帧数
    index = torch.linspace(0, frames - 1, num_frames, device=tokens.device).round().long()  # 均匀帧下标
    return tokens[:, index].reshape(batch, num_frames * patches, dim)  # (B,budget,D)


def keyframe_tokens(tokens: torch.Tensor, video: torch.Tensor, budget: int) -> torch.Tensor:  # 关键帧采样
    """按帧能量取 top-k 帧（toy 关键帧检测），返回 (B,budget,D)。"""  # 函数说明
    batch, frames, patches, dim = tokens.shape  # 取维度
    num_frames = budget // patches  # 需要采样的帧数
    score = video.abs().mean(dim=(2, 3))  # (B,T) 帧能量
    index = score.topk(num_frames, dim=1).indices  # (B,f) 能量最高的帧
    index = index.sort(dim=1).values  # 按时间升序
    gather_index = index[:, :, None, None].expand(-1, -1, patches, dim)  # (B,f,P,D)
    selected = tokens.gather(1, gather_index)  # (B,f,P,D)
    return selected.reshape(batch, num_frames * patches, dim)  # (B,budget,D)


def spatial_pool_tokens(tokens: torch.Tensor, budget: int) -> torch.Tensor:  # 空间池化
    """每帧 P 个 patch 平均成 1 个 token，均匀取 budget 帧，返回 (B,budget,D)。"""  # 函数说明
    batch, frames, patches, dim = tokens.shape  # 取维度
    num_frames = min(budget, frames)  # 取的帧数
    index = torch.linspace(0, frames - 1, num_frames, device=tokens.device).round().long()  # 均匀帧下标
    return tokens[:, index].mean(dim=2)  # (B,budget,D)


def temporal_pool_tokens(tokens: torch.Tensor, budget: int) -> torch.Tensor:  # 时间池化
    """把全部 T 帧分成 budget//P 组，组内平均，返回 (B,budget,D)。"""  # 函数说明
    batch, frames, patches, dim = tokens.shape  # 取维度
    num_groups = budget // patches  # 时间组数
    group = torch.arange(frames, device=tokens.device) * num_groups // frames  # (T,) 每组帧下标
    pooled = []  # 各组池化结果
    for group_index in range(num_groups):  # 逐时间组
        mask = group == group_index  # (T,) 帧掩码
        pooled.append(tokens[:, mask].mean(dim=1))  # (B,P,D) 组内时间平均
    return torch.stack(pooled, dim=1).reshape(batch, budget, dim)  # (B,budget,D)


class PerceiverCompressor(nn.Module):  # Perceiver/query 压缩器
    """budget 个可学习 query 对全部视觉 token 做一次交叉注意力。"""  # 类说明
    def __init__(self, dim: int = 32, num_queries: int = 8, heads: int = 4) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.num_queries = num_queries  # query 数即 token 预算
        self.heads = heads  # 注意力头数
        self.scale = (dim // heads) ** -0.5  # 缩放因子
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)  # 可学习 query
        self.norm_query = nn.LayerNorm(dim)  # query 归一化
        self.q_proj = nn.Linear(dim, dim)  # query 投影
        self.norm_kv = nn.LayerNorm(dim)  # 视觉 token 归一化
        self.kv_proj = nn.Linear(dim, dim * 2)  # K/V 投影
        self.out_proj = nn.Linear(dim, dim)  # 输出投影
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))  # 前馈网络

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # tokens (B,N,D)
        batch, num_tokens, dim = tokens.shape  # 取维度
        q = self.q_proj(self.norm_query(self.queries))[None].expand(batch, -1, -1)  # (B,M,D)
        q = q.reshape(batch, self.num_queries, self.heads, dim // self.heads).permute(0, 2, 1, 3)  # (B,H,M,Dh)
        kv = self.kv_proj(self.norm_kv(tokens)).reshape(batch, num_tokens, 2, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)  # (2,B,H,N,Dh)
        k, v = kv[0], kv[1]  # 拆 K/V
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B,H,M,N)
        attn = attn.softmax(dim=-1)  # query 对视觉 token 的注意力
        pooled = (attn @ v).transpose(1, 2).reshape(batch, self.num_queries, dim)  # (B,M,D)
        out = self.queries[None] + self.out_proj(pooled)  # query 残差
        out = out + self.mlp(out)  # 前馈残差
        return out  # (B,M,D)


class VideoQAModel(nn.Module):  # 视频 QA 阅读器
    """帧编码 + 指定 token 压缩器 + 问题 token 前置的 Transformer 阅读器。"""  # 类说明
    def __init__(self, method: str, budget: int, dim: int = 32, num_classes: int = NUM_SYMBOLS) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.method = method  # 压缩方法
        self.budget = budget  # token 预算
        self.encoder = FrameEncoder(dim)  # 帧编码器
        self.task_embed = nn.Embedding(NUM_TASKS, dim)  # 任务嵌入
        self.arg_embed = nn.Embedding(NUM_SYMBOLS + 1, dim)  # 问题参数嵌入（含 padding）
        self.perceiver = PerceiverCompressor(dim, budget) if method == "perceiver" else None  # 可选 Perceiver
        self.blocks = nn.Sequential(AttentionBlock(dim), AttentionBlock(dim))  # 阅读器 Transformer
        self.head = nn.Linear(dim, num_classes)  # 分类头

    def compress(self, tokens: torch.Tensor, video: torch.Tensor) -> torch.Tensor:  # 按方法压缩 token
        """根据 self.method 返回 (B,budget,D) 的视觉 token。"""  # 函数说明
        if self.method == "uniform":  # 均匀采样
            return uniform_tokens(tokens, self.budget)  # (B,budget,D)
        if self.method == "keyframe":  # 关键帧
            return keyframe_tokens(tokens, video, self.budget)  # (B,budget,D)
        if self.method == "spatial_pool":  # 空间池化
            return spatial_pool_tokens(tokens, self.budget)  # (B,budget,D)
        if self.method == "temporal_pool":  # 时间池化
            return temporal_pool_tokens(tokens, self.budget)  # (B,budget,D)
        return self.perceiver(tokens.reshape(tokens.size(0), -1, tokens.size(-1)))  # perceiver 压缩

    def forward(self, video: torch.Tensor, task: torch.Tensor, arg1: torch.Tensor, arg2: torch.Tensor) -> torch.Tensor:  # 前向
        batch, frames, _, _ = video.shape  # 取维度
        tokens = self.encoder(video)  # (B,T,P,D)
        tokens = tokens + sinusoidal_positions(frames, tokens.size(-1), video.device)[None, :, None]  # 加时间位置编码
        tokens = self.compress(tokens, video)  # (B,M,D) 压缩后的视觉 token
        question = self.task_embed(task) + self.arg_embed(arg1) + self.arg_embed(arg2)  # (B,D) 问题嵌入
        x = torch.cat([question[:, None], tokens], dim=1)  # (B,1+M,D) 前置问题 token
        x = self.blocks(x)  # (B,1+M,D) 跨 token 阅读
        return self.head(x[:, 0])  # (B,num_classes) 用问题位置读出答案


class StreamingMemory(nn.Module):  # 流式记忆摘要
    """固定数量 memory 槽位，对每个新块做交叉注意力读入并用门控更新。"""  # 类说明
    def __init__(self, dim: int = 32, slots: int = MEM_SLOTS) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.slots = slots  # 槽位数
        self.init = nn.Parameter(torch.zeros(slots, dim))  # 初始记忆
        self.norm_memory = nn.LayerNorm(dim)  # 记忆归一化
        self.query = nn.Linear(dim, dim)  # 记忆 query 投影
        self.kv = nn.Linear(dim, dim * 2)  # 新块 K/V 投影
        self.gate = nn.Linear(dim * 2, dim)  # 门控网络

    def forward(self, memory: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:  # 记忆更新
        batch, slots, dim = memory.shape  # 取维度
        q = self.query(self.norm_memory(memory))  # (B,S,D)
        kv = self.kv(chunk)  # (B,K,2D)
        k, v = kv.chunk(2, dim=-1)  # (B,K,D)
        attn = (q @ k.transpose(1, 2)) / math.sqrt(dim)  # (B,S,K)
        attn = attn.softmax(dim=-1)  # 每个槽位读新块
        read = attn @ v  # (B,S,D)
        gate = torch.sigmoid(self.gate(torch.cat([memory, read], dim=-1)))  # (B,S,D)
        return gate * memory + (1.0 - gate) * read  # (B,S,D) 门控更新


class StreamingQAModel(nn.Module):  # 流式长视频 QA 模型
    """把长视频分块送入 memory 更新，最后用固定槽位回答 QA。"""  # 类说明
    def __init__(self, dim: int = 32) -> None:  # 初始化
        super().__init__()  # 父类初始化
        self.encoder = FrameEncoder(dim)  # 帧编码器
        self.memory = StreamingMemory(dim, MEM_SLOTS)  # 流式记忆
        self.task_embed = nn.Embedding(NUM_TASKS, dim)  # 任务嵌入
        self.arg_embed = nn.Embedding(NUM_SYMBOLS + 1, dim)  # 问题参数嵌入
        self.blocks = nn.Sequential(AttentionBlock(dim), AttentionBlock(dim))  # 阅读器
        self.head = nn.Linear(dim, NUM_SYMBOLS)  # 分类头

    def forward(self, video: torch.Tensor, task: torch.Tensor, arg1: torch.Tensor, arg2: torch.Tensor) -> torch.Tensor:  # 前向
        batch, frames, _, _ = video.shape  # 取维度
        tokens = self.encoder(video)  # (B,T,P,D)
        tokens = tokens + sinusoidal_positions(frames, tokens.size(-1), video.device)[None, :, None]  # 加时间位置编码
        memory = self.memory.init[None].expand(batch, -1, -1).clone()  # (B,S,D) 初始记忆
        for start in range(0, frames, CHUNK):  # 按块流式处理
            chunk = tokens[:, start:start + CHUNK].reshape(batch, -1, tokens.size(-1))  # (B,C*P,D)
            memory = self.memory(memory, chunk)  # 更新记忆摘要
        question = self.task_embed(task) + self.arg_embed(arg1) + self.arg_embed(arg2)  # (B,D)
        x = torch.cat([question[:, None], memory], dim=1)  # (B,1+S,D)
        x = self.blocks(x)  # (B,1+S,D)
        return self.head(x[:, 0])  # (B,num_classes)
