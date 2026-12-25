"""Tiny seq2seq TTS model: phonemes -> toy spectral frames.

This is a deliberately small mechanism-level model, not Tacotron.
It keeps the pieces the course needs: an encoder, content-based
attention, an attention RNN, a decoder RNN, a reduction factor of
two frames per step, a stop head, and teacher-forced training.
"""

from __future__ import annotations  # 允许类型注解延迟求值，简化长注解
import torch  # 导入 PyTorch 主包
from torch import nn  # 导入 nn，后面使用 Embedding/GRU/GRUCell 等层
from torch.nn import functional as F  # 导入函数式算子，用于卷积、归一化和损失

PAD_ID = 0  # 填充音素的 id，训练时不计入损失和注意力
N_PHONEMES = 12  # 合成音素词表大小；真实 TTS 词表通常更大
N_MELS = 8  # toy 频谱的维度；真实 Tacotron 用 80 维梅尔频谱
FRAMES_PER_STEP = 2  # 每个解码步输出 2 帧，模拟 Tacotron 的 reduction factor


def make_prototypes(seed: int = 0) -> torch.Tensor:  # 构造确定性的 toy 音素频谱原型
    generator = torch.Generator().manual_seed(seed)  # 独立随机生成器，避免受全局种子影响
    raw = torch.randn(N_PHONEMES, N_MELS, generator=generator)  # (12, 8) 个随机基向量
    kernel = torch.tensor([[[0.25, 0.5, 0.25]]])  # 1D 平滑核，让频谱看起来更连续
    smooth = F.conv1d(raw.unsqueeze(1), kernel, padding=1).squeeze(1)  # 沿频率维平滑，形状不变
    return F.normalize(smooth, dim=-1)  # 每个原型归一化到单位长度，稳定训练尺度


def make_toy_batch(  # 合成一批“音素序列 -> toy 频谱帧”的训练数据
    prototypes: torch.Tensor,  # (12, 8) 的音素原型
    batch_size: int,  # batch 大小
    generator: torch.Generator,  # 数据随机生成器
    max_len: int = 10,  # 音素序列最大长度
    device: torch.device | str = "cpu",  # 数据最终所在设备
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回 src、targets、lengths
    lengths = torch.randint(4, max_len + 1, (batch_size,), generator=generator)  # 长度 4 到 max_len
    lengths = lengths.to(device)  # 长度张量放到目标设备
    src = torch.zeros(batch_size, max_len, dtype=torch.long, device=device)  # 全零填充的输入 (B,T)
    for row in range(batch_size):  # 逐条序列写入随机音素
        n = int(lengths[row].item())  # 当前样本的有效长度
        ids = torch.randint(1, N_PHONEMES + 1, (n,), generator=generator)  # 音素 id 从 1 开始，0 留给填充
        src[row, :n] = ids.to(device)  # 写入该样本的有效位置
    indices = (src - 1).clamp(min=0)  # 音素 id -> 原型下标；填充位置临时映射到 0
    cur = prototypes.to(device)[indices]  # (B,T,8) 当前音素原型
    left = torch.cat([cur[:, :1, :], cur[:, :-1, :]], dim=1)  # 前一个音素的原型，开头复制自己
    right = torch.cat([cur[:, 1:, :], cur[:, -1:, :]], dim=1)  # 后一个音素的原型，结尾复制自己
    first = 0.55 * cur + 0.30 * left + 0.15 * right  # 每步第 1 帧：较强的协同发音混合
    second = 0.70 * cur + 0.15 * left + 0.15 * right  # 每步第 2 帧：更接近当前音素
    targets = torch.stack([first, second], dim=2)  # (B,T,2,8) 每步两帧
    valid = torch.arange(max_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)  # 有效位置掩码 (B,T)
    targets = targets * valid[:, :, None, None].to(targets.dtype)  # 填充位置的目标清零
    return src, targets, lengths  # 返回输入 id、目标帧和真实长度


class BahdanauAttention(nn.Module):  # 加性（content-based）注意力，像 Tacotron 的解码器注意力
    def __init__(self, enc_dim: int, query_dim: int, attn_dim: int = 64) -> None:  # 初始化注意力参数
        super().__init__()  # 注册子模块和参数
        self.query = nn.Linear(query_dim, attn_dim)  # 把解码器状态投到注意力空间
        self.key = nn.Linear(enc_dim, attn_dim)  # 把编码器每个位置投到注意力空间
        self.score = nn.Linear(attn_dim, 1)  # 把 tanh 后的向量打成标量分数

    def forward(  # 根据 query 对 memory 做加权求和
        self,  # 当前模块
        query: torch.Tensor,  # (B,D) 解码器状态
        memory: torch.Tensor,  # (B,S,E) 编码器输出
        mask: torch.Tensor,  # (B,S) 布尔掩码，True 表示有效位置
    ) -> tuple[torch.Tensor, torch.Tensor]:  # 返回 context 和注意力权重
        q = self.query(query).unsqueeze(1)  # (B,1,A) 便于和所有源位置广播
        k = self.key(memory)  # (B,S,A) 每个源位置的键
        energies = self.score(torch.tanh(q + k)).squeeze(-1)  # (B,S) 加性注意力分数
        energies = energies.masked_fill(~mask, -1e9)  # 把填充位置压到极低分
        weights = torch.softmax(energies, dim=-1)  # (B,S) 每个源位置的权重和为 1
        context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)  # (B,E) 加权汇编码器信息
        return context, weights  # 返回上下文向量和权重，后者可用于观察对齐


class TinyAttentionTTS(nn.Module):  # 极小的注意力 seq2seq TTS 模型
    def __init__(  # 初始化模型
        self,  # 当前实例
        n_mels: int = N_MELS,  # 频谱帧维度
        emb_dim: int = 32,  # 音素 embedding 维度
        hidden: int = 64,  # GRU 隐藏维度
        pre_dim: int = 32,  # 解码器 pre-net 输出维度
        dropout: float = 0.1,  # pre-net 的 dropout 比例，模拟 Tacotron 的正则化
    ) -> None:  # 无返回值
        super().__init__()  # 调用 nn.Module 构造函数
        self.n_mels = n_mels  # 保存频谱维度，生成时会用到
        self.embedding = nn.Embedding(N_PHONEMES + 1, emb_dim, padding_idx=PAD_ID)  # 音素 id 查表
        self.encoder = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)  # 双向 GRU 编码器
        self.prenet = nn.Sequential(  # 解码器 pre-net：压维、非线性、随机丢弃，增加鲁棒性
            nn.Linear(n_mels, pre_dim),  # 输入上一帧频谱
            nn.ReLU(),  # 非线性激活
            nn.Dropout(dropout),  # 训练时随机置零，缓解自回归输入的曝光偏差
            nn.Linear(pre_dim, pre_dim),  # 再变换一次
            nn.ReLU(),  # 第二个非线性
            nn.Dropout(dropout),  # 第二个 dropout
        )  # 结束 Sequential
        self.attention_rnn = nn.GRUCell(pre_dim, hidden)  # 注意力 RNN：产生注意力查询
        self.attention = BahdanauAttention(2 * hidden, hidden)  # 双向编码器输出维度是 2*hidden
        self.decoder_rnn = nn.GRUCell(hidden + 2 * hidden, hidden)  # 解码器 RNN 输入为注意力状态和上下文
        self.frame_head = nn.Linear(hidden, FRAMES_PER_STEP * n_mels)  # 一次回归两步对应的 2 帧
        self.stop_head = nn.Linear(hidden, 1)  # 预测这一帧是否是序列结束

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # 编码器前向
        embedded = self.embedding(src)  # (B,S,emb)
        memory, _ = self.encoder(embedded)  # (B,S,2*hidden) 编码器所有位置的表示
        mask = src.ne(PAD_ID)  # (B,S) 填充位置为 False
        return memory, mask  # 返回记忆和有效位置掩码

    def _step(  # 执行一个解码步：注意力 RNN -> 注意力 -> 解码器 RNN -> 预测
        self,  # 当前模块
        frame: torch.Tensor,  # (B,n_mels) 上一步喂入的频谱帧
        attention_hidden: torch.Tensor,  # (B,hidden) 注意力 RNN 状态
        decoder_hidden: torch.Tensor,  # (B,hidden) 解码器 RNN 状态
        memory: torch.Tensor,  # (B,S,2*hidden) 编码器输出
        mask: torch.Tensor,  # (B,S) 有效位置掩码
    ) -> tuple[torch.Tensor, ...]:  # 返回新状态、两帧预测、停止 logit 和注意力权重
        pre = self.prenet(frame)  # (B,pre_dim) pre-net 处理上一帧
        attention_hidden = self.attention_rnn(pre, attention_hidden)  # 更新注意力 RNN 状态
        context, weights = self.attention(attention_hidden, memory, mask)  # 计算上下文与对齐权重
        decoder_input = torch.cat([attention_hidden, context], dim=-1)  # (B,hidden+2*hidden)
        decoder_hidden = self.decoder_rnn(decoder_input, decoder_hidden)  # 更新解码器 RNN 状态
        frames = self.frame_head(decoder_hidden).view(-1, FRAMES_PER_STEP, self.n_mels)  # (B,2,n_mels)
        stop_logit = self.stop_head(decoder_hidden)  # (B,1) 停止概率的 logit
        return attention_hidden, decoder_hidden, frames, stop_logit, weights  # 返回本步结果

    def forward(  # 训练/教师强制前向：一次并行跑完所有解码步
        self,  # 当前模块
        src: torch.Tensor,  # (B,S) 音素 id
        decoder_inputs: torch.Tensor,  # (B,T,n_mels) 每个解码步的输入帧（教师强制时右移的目标）
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回帧预测、停止 logits、注意力权重
        memory, mask = self.encode(src)  # 编码输入
        batch_size, steps = decoder_inputs.shape[0], decoder_inputs.shape[1]  # 取 batch 步数
        attention_hidden = torch.zeros(batch_size, memory.size(-1) // 2, device=memory.device)  # 初始注意力状态
        decoder_hidden = torch.zeros(batch_size, memory.size(-1) // 2, device=memory.device)  # 初始解码器状态
        frames_list, stop_list, weight_list = [], [], []  # 收集每一步的输出
        for step in range(steps):  # 逐步展开，和自回归推理的步数一致
            attention_hidden, decoder_hidden, frames, stop_logit, weights = self._step(  # 执行一步
                decoder_inputs[:, step, :], attention_hidden, decoder_hidden, memory, mask  # 传入当前输入帧和状态
            )  # 结束一步调用
            frames_list.append(frames)  # 收集 (B,2,n_mels)
            stop_list.append(stop_logit.squeeze(-1))  # 收集 (B,)
            weight_list.append(weights)  # 收集 (B,S)
        frames = torch.stack(frames_list, dim=1)  # (B,T,2,n_mels)
        stop_logits = torch.stack(stop_list, dim=1)  # (B,T)
        weights = torch.stack(weight_list, dim=1)  # (B,T,S) 每一步对每个音素的注意力
        return frames, stop_logits, weights  # 返回全部输出

    @torch.no_grad()  # 推理不需要梯度
    def generate(  # 自回归生成：用自己上一步的预测帧作为下一步输入
        self,  # 当前模块
        src: torch.Tensor,  # (B,S) 音素 id
        max_steps: int,  # 最多生成多少帧组
        stop_threshold: float = 0.5,  # 停止概率阈值，仅用于报告预测长度
    ) -> tuple[torch.Tensor, torch.Tensor]:  # 返回帧（B,T,2,n_mels）和停止概率（B,T）
        memory, mask = self.encode(src)  # 编码输入
        batch_size = memory.size(0)  # batch 大小
        hidden = memory.size(-1) // 2  # 单向隐藏维度
        attention_hidden = torch.zeros(batch_size, hidden, device=memory.device)  # 初始注意力状态
        decoder_hidden = torch.zeros(batch_size, hidden, device=memory.device)  # 初始解码器状态
        frame = torch.zeros(batch_size, self.n_mels, device=memory.device)  # 第 0 步输入全零帧
        frames_list, stop_list = [], []  # 收集生成结果
        for step in range(max_steps):  # 自回归循环
            attention_hidden, decoder_hidden, frames, stop_logit, _ = self._step(  # 用模型自己的输入解码一步
                frame, attention_hidden, decoder_hidden, memory, mask  # 当前输入帧是上一步的预测
            )  # 结束一步调用
            frames_list.append(frames)  # 收集两帧预测
            stop_list.append(torch.sigmoid(stop_logit.squeeze(-1)))  # 收集停止概率
            frame = frames[:, -1, :]  # 取两步中的最后一帧作为下一步输入（对应 Tacotron 推理）
        frames = torch.stack(frames_list, dim=1)  # (B,T,2,n_mels)
        stop_probs = torch.stack(stop_list, dim=1)  # (B,T)
        return frames, stop_probs  # 返回生成结果；停止阈值由外部计算长度

    @staticmethod  # 静态方法，不依赖模块实例
    def teacher_inputs(target: torch.Tensor) -> torch.Tensor:  # 从目标帧构造教师强制输入
        inputs = torch.zeros_like(target[:, :, 0, :])  # (B,T,n_mels) 第 0 步输入全零
        inputs[:, 1:, :] = target[:, :-1, 1, :]  # 第 t 步输入第 t-1 步的第二帧，和推理一致
        return inputs  # 返回右移后的输入帧

    @staticmethod  # 静态方法
    def loss(  # 计算教师强制训练损失
        pred_frames: torch.Tensor,  # (B,T,2,n_mels) 帧预测
        stop_logits: torch.Tensor,  # (B,T) 停止 logits
        target: torch.Tensor,  # (B,T,2,n_mels) 真实帧
        lengths: torch.Tensor,  # (B,) 真实长度（以解码步计）
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 返回总损失、帧损失、停止损失
        steps = target.size(1)  # 最大解码步数
        valid = torch.arange(steps, device=target.device).unsqueeze(0) < lengths.unsqueeze(1)  # (B,T)
        frame_mask = valid[:, :, None, None].to(target.dtype)  # 广播到 (B,T,1,1)
        frame_loss = ((pred_frames - target).abs() * frame_mask).sum()  # 只统计有效位置的 L1 误差
        frame_loss = frame_loss / (frame_mask.sum() * FRAMES_PER_STEP * target.size(-1))  # 归一化为平均每元素 L1
        stop_target = torch.zeros_like(stop_logits)  # (B,T) 停止标签，默认 0
        stop_target.scatter_(1, (lengths - 1).unsqueeze(1), 1.0)  # 只在最后一个有效步标 1
        stop_loss = F.binary_cross_entropy_with_logits(stop_logits, stop_target)  # 停止头的二元交叉熵
        total = frame_loss + 0.5 * stop_loss  # 帧损失和停止损失加权相加
        return total, frame_loss, stop_loss  # 返回三项，日志里分别打印
