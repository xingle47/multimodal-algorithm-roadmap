# 离线参考实现：由本课程 impl/core.py 自动复制，供无网络环境阅读。
# 它不是上游官方仓库源码；上游链接和许可见 code/SOURCES.md。
"""Minimal multimodal DPO: a tiny image-conditioned caption policy.

The image is a synthetic 16x16 color tile; the response is one of four
equal-length color words. The policy is a small CNN image encoder followed by
a GRU character decoder. DPO compares this trainable policy with a frozen copy
of the initial model, using only chosen/rejected response pairs.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入神经网络模块
import torch.nn.functional as F  # 使用 log_softmax 和 logsigmoid

CANDIDATE_WORDS = ("cyan", "gold", "gray", "pink")  # 四个等长候选颜色词，便于批量计算
CANDIDATE_IDS = None  # 占位，真正的字符编号由 build_candidate_ids 生成


def build_vocab() -> dict[str, int]:  # 构造字符级词表
    chars = sorted(set("".join(CANDIDATE_WORDS)))  # 收集四个单词的全部不重复字符
    stoi = {ch: i + 2 for i, ch in enumerate(chars)}  # 普通字符从 2 开始编号
    stoi["<bos>"] = 0  # 0 号 token 用作解码器起始符
    stoi["<eos>"] = 1  # 1 号 token 用作回答结束符
    return stoi  # 返回字符到编号的映射


def encode_response(word: str, stoi: dict[str, int]) -> torch.Tensor:  # 把单词编码成字符编号加 EOS
    ids = [stoi[ch] for ch in word]  # 逐个字符查表
    ids.append(stoi["<eos>"])  # 末尾追加结束符
    return torch.tensor(ids, dtype=torch.long)  # 返回一维 LongTensor


def build_candidate_ids(stoi: dict[str, int]) -> torch.Tensor:  # 构造四个候选回答的编号矩阵
    rows = [encode_response(word, stoi) for word in CANDIDATE_WORDS]  # 每个颜色词编码成一行
    return torch.stack(rows, dim=0)  # 得到 (4, 5) 的候选回答矩阵


class ImageEncoder(nn.Module):  # 小型 CNN，把颜色图压成条件向量
    def __init__(self, hidden_dim: int = 48) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.net = nn.Sequential(  # 两层卷积加全局池化
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),  # 16x16 -> 8x8
            nn.ReLU(),  # 非线性激活
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 8x8 -> 4x4
            nn.ReLU(),  # 非线性激活
            nn.AdaptiveAvgPool2d((1, 1)),  # 对空间位置求平均
            nn.Flatten(),  # 展平成 (B, 32)
        )  # 结束卷积主干
        self.proj = nn.Linear(32, hidden_dim)  # 映射到解码器的隐藏维度

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # 输入 (B, 3, 16, 16) 图像
        features = self.net(images)  # 提取视觉特征
        return self.proj(features)  # 输出 (B, hidden_dim)


class TinyCaptionLM(nn.Module):  # 图像条件字符级 GRU 语言模型
    def __init__(self, vocab_size: int, hidden_dim: int = 48) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.image_encoder = ImageEncoder(hidden_dim)  # 图像编码器
        self.embedding = nn.Embedding(vocab_size, hidden_dim)  # 字符嵌入表
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)  # 单步 GRU，用于自回归解码
        self.head = nn.Linear(hidden_dim, vocab_size)  # 输出每个字符的 logits
        self.bos_id = 0  # 起始符编号固定为 0

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:  # 图像特征作为 GRU 初始隐藏状态
        return torch.tanh(self.image_encoder(images))  # 压缩到 [-1, 1]

    def logits(self, images: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:  # 按给定输入字符预测每一步 logits
        batch = images.size(0)  # 批大小
        hidden = self.encode_image(images)  # (B, H) 初始隐藏状态
        outputs = []  # 记录每个时间步的 logits
        for step in range(inputs.size(1)):  # 逐时间步展开
            token = self.embedding(inputs[:, step])  # (B, H) 当前输入字符
            hidden = self.gru(token, hidden)  # 更新 GRU 状态
            outputs.append(self.head(hidden))  # 记录 (B, V) logits
        return torch.stack(outputs, dim=1)  # 堆成 (B, L, V)

    def sequence_logprobs(self, images: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:  # 计算整段回答的 log 概率
        batch = images.size(0)  # 批大小
        bos = torch.full((batch, 1), self.bos_id, dtype=torch.long, device=images.device)  # 每行一个 BOS
        inputs = torch.cat([bos, target_ids[:, :-1]], dim=1)  # 输入为 BOS 加目标前缀
        logits = self.logits(images, inputs)  # 每一步预测下一个字符
        log_probs = F.log_softmax(logits, dim=-1)  # 转成 log 概率
        picked = log_probs.gather(2, target_ids.unsqueeze(-1)).squeeze(-1)  # 取出真实目标字符的 log 概率
        return picked.sum(dim=1)  # 对整段回答求和，得到 (B,)


def dpo_objective(policy: TinyCaptionLM, reference: TinyCaptionLM, images: torch.Tensor, chosen_ids: torch.Tensor, rejected_ids: torch.Tensor, beta: float):  # 计算 DPO loss 和隐式 reward margin
    policy_chosen = policy.sequence_logprobs(images, chosen_ids)  # 当前策略对 chosen 的 log 概率
    policy_rejected = policy.sequence_logprobs(images, rejected_ids)  # 当前策略对 rejected 的 log 概率
    with torch.no_grad():  # 参考模型不参与反向传播
        ref_chosen = reference.sequence_logprobs(images, chosen_ids)  # 冻结参考模型对 chosen 的 log 概率
        ref_rejected = reference.sequence_logprobs(images, rejected_ids)  # 冻结参考模型对 rejected 的 log 概率
    chosen_reward = beta * (policy_chosen - ref_chosen)  # 隐式奖励 r(x, chosen)
    rejected_reward = beta * (policy_rejected - ref_rejected)  # 隐式奖励 r(x, rejected)
    margin = chosen_reward - rejected_reward  # 偏好 margin
    loss = -F.logsigmoid(margin).mean()  # DPO 二元偏好负对数似然
    return loss, margin.detach().mean(), chosen_reward.detach(), rejected_reward.detach()  # 返回 loss、平均 margin 与奖励


@torch.no_grad()  # 候选评估不需要梯度
def candidate_logprobs(model: TinyCaptionLM, images: torch.Tensor, candidate_ids: torch.Tensor) -> torch.Tensor:  # 每张图对四个候选词的 log 概率
    batch = images.size(0)  # 批大小
    scores = []  # 收集四个候选词
    for index in range(candidate_ids.size(0)):  # 遍历候选词
        targets = candidate_ids[index].unsqueeze(0).expand(batch, -1)  # (B, L) 复制同一候选词
        scores.append(model.sequence_logprobs(images, targets))  # 计算该候选词的整句 log 概率
    return torch.stack(scores, dim=1)  # (B, 4)


@torch.no_grad()  # 评测不需要梯度
def evaluate_candidates(policy: TinyCaptionLM, reference: TinyCaptionLM, images: torch.Tensor, candidate_ids: torch.Tensor, labels: torch.Tensor):  # 计算候选答案准确率和 KL
    policy_logits = candidate_logprobs(policy, images, candidate_ids)  # 策略在四个候选词上的未归一化分数
    reference_logits = candidate_logprobs(reference, images, candidate_ids)  # 参考模型分数
    policy_probs = F.softmax(policy_logits, dim=-1)  # 归一化成四类分布
    reference_probs = F.softmax(reference_logits, dim=-1)  # 参考分布
    accuracy = (policy_logits.argmax(dim=-1) == labels).float().mean().item()  # 策略选对真实颜色词的比例
    reference_accuracy = (reference_logits.argmax(dim=-1) == labels).float().mean().item()  # 参考模型准确率
    log_ratio = policy_probs.clamp_min(1e-9).log() - reference_probs.clamp_min(1e-9).log()  # log p - log q
    kl = (policy_probs * log_ratio).sum(dim=-1).mean().item()  # 候选回答空间上的 KL(policy || reference)
    return accuracy, reference_accuracy, kl  # 返回准确率、参考准确率和 KL


@torch.no_grad()  # 偏好统计不需要梯度
def preference_stats(model: TinyCaptionLM, images: torch.Tensor, chosen_ids: torch.Tensor, rejected_ids: torch.Tensor):  # 计算 chosen 是否胜出以及原始 log 概率 margin
    chosen = model.sequence_logprobs(images, chosen_ids)  # chosen 整句 log 概率
    rejected = model.sequence_logprobs(images, rejected_ids)  # rejected 整句 log 概率
    margins = chosen - rejected  # 原始 log 概率差
    accuracy = (margins > 0).float().mean().item()  # chosen 得分更高的比例
    return accuracy, margins.mean().item()  # 返回偏好准确率和平均 margin
