"""A tiny GLM-4.1V style RLCS policy.

GLM-4.1V-Thinking uses RLCS (Reinforcement Learning with Curriculum
Sampling). This lab keeps the online policy-gradient part and puts the
curriculum logic in the training script.
"""

from __future__ import annotations  # 延迟类型注解求值
import torch  # 导入 PyTorch
from torch import nn  # 导入 nn 层


class PolicyNet(nn.Module):  # CIFAR 小图像分类策略
    def __init__(self, num_classes: int = 10, d_model: int = 64) -> None:  # 构造函数
        super().__init__()  # 初始化父类
        self.encoder = nn.Sequential(  # 图像编码
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.BatchNorm2d(32),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(64),  # BN
            nn.ReLU(inplace=True),  # 激活
            nn.Conv2d(64, d_model, kernel_size=3, stride=1, padding=1),  # 8 -> 8
            nn.ReLU(inplace=True),  # 激活
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局池化
        )  # 结束 encoder
        self.head = nn.Linear(d_model, num_classes)  # 输出 logits

    def forward(self, images: torch.Tensor) -> torch.Tensor:  # images: (B,3,32,32)
        features = self.encoder(images).flatten(1)  # (B,d_model)
        return self.head(features)  # (B,num_classes)


def grpo_loss(logits: torch.Tensor, labels: torch.Tensor, group_size: int = 4, entropy_coef: float = 0.01):  # 组内归一化策略梯度
    distribution = torch.distributions.Categorical(logits=logits)  # 类别分布
    actions = distribution.sample((group_size,))  # (G,B) 个采样动作
    log_probs = distribution.log_prob(actions)  # (G,B)
    rewards = (actions == labels.unsqueeze(0)).float()  # 正确为 1
    mean = rewards.mean(dim=0, keepdim=True)  # 组内均值
    std = rewards.std(dim=0, keepdim=True, unbiased=False) + 1e-6  # 组内标准差
    advantages = (rewards - mean) / std  # 相对优势
    policy_loss = -(advantages * log_probs).mean()  # 策略梯度损失
    entropy = distribution.entropy().mean()  # 熵
    return policy_loss - entropy_coef * entropy, rewards.mean()  # 损失与平均奖励
