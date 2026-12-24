"""长视频 token 压缩与 streaming memory 实验（合成数据，固定 seed）。"""  # 模块说明
from __future__ import annotations  # 延迟类型注解求值
import sys  # 修改导入路径
import time  # 计时
from pathlib import Path  # 路径处理
import torch  # 导入 PyTorch
import torch.nn.functional as F  # 导入函数式接口

sys.path.insert(0, str(Path(__file__).resolve().parent))  # 从本目录导入 core
from core import (  # 导入本目录实现
    BUDGETS,  # token 预算列表
    MEM_SLOTS,  # streaming memory 槽位数
    NUM_SYMBOLS,  # 符号数
    NUM_TASKS,  # 任务数
    T_LONG,  # streaming 视频帧数
    StreamingQAModel,  # 流式 QA 模型
    VideoQAModel,  # 压缩+QA 模型
    make_qa_dataset,  # 合成长视频 QA 数据
)  # 结束导入


def train_qa(model: torch.nn.Module, split: tuple[torch.Tensor, ...], steps: int = 80, batch_size: int = 32, lr: float = 3e-3) -> None:  # 训练 QA 模型
    """随机 batch 交叉熵训练，五个张量依次为视频、任务、两个参数、答案。"""  # 函数说明
    videos, tasks, arg1, arg2, answers = split  # 拆数据
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 优化器
    model.train()  # 训练模式
    for step in range(steps):  # 训练循环
        index = torch.randint(0, videos.size(0), (batch_size,), device=videos.device)  # 随机 batch
        logits = model(videos[index], tasks[index], arg1[index], arg2[index])  # (B,num_classes)
        loss = F.cross_entropy(logits, answers[index])  # 交叉熵损失
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数


@torch.no_grad()  # 评估不记录梯度
def accuracy(model: torch.nn.Module, split: tuple[torch.Tensor, ...]) -> float:  # 评估 QA 准确率
    """在整个测试集上返回 top-1 准确率。"""  # 函数说明
    videos, tasks, arg1, arg2, answers = split  # 拆数据
    model.eval()  # 评估模式
    pred = model(videos, tasks, arg1, arg2).argmax(dim=1)  # 预测答案
    return (pred == answers).float().mean().item()  # 返回准确率


@torch.no_grad()  # 计时不记录梯度
def latency_ms(model: torch.nn.Module, split: tuple[torch.Tensor, ...], repeats: int = 3) -> float:  # 测量每个视频的平均延迟
    """在测试集上重复前向多次，返回每视频毫秒数（含编码+压缩+QA）。"""  # 函数说明
    videos, tasks, arg1, arg2, _ = split  # 拆数据
    model.eval()  # 评估模式
    if videos.is_cuda:  # GPU 需要同步
        torch.cuda.synchronize()  # 同步 GPU
    start = time.perf_counter()  # 开始计时
    for _ in range(repeats):  # 重复多次
        model(videos, tasks, arg1, arg2)  # 前向
    if videos.is_cuda:  # GPU 需要同步
        torch.cuda.synchronize()  # 同步 GPU
    return (time.perf_counter() - start) * 1000.0 / (repeats * videos.size(0))  # 每视频毫秒数


def kv_cache_mb(tokens: int, layers: int = 28, hidden: int = 3584, bytes_per_value: int = 2) -> float:  # 估算视觉 token 的 KV cache
    """按 28 层、hidden=3584、fp16 估算视觉 token 的 KV cache 显存(MB)。"""  # 函数说明
    return tokens * 2 * layers * hidden * bytes_per_value / (1024.0 ** 2)  # K 与 V 两份


def main() -> None:  # 主实验
    torch.manual_seed(0)  # 固定随机种子
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备
    print(f"device={device}")  # 打印设备
    start = time.perf_counter()  # 开始计时
    train = tuple(tensor.to(device) for tensor in make_qa_dataset(512, 101))  # 512 条训练 QA
    test = tuple(tensor.to(device) for tensor in make_qa_dataset(256, 202))  # 256 条测试 QA
    print(f"train video={tuple(train[0].shape)} test={tuple(test[0].shape)} tasks={NUM_TASKS} symbols={NUM_SYMBOLS} chance={1.0 / NUM_SYMBOLS:.3f}")  # 打印关键形状
    print(f"{'method':13s} {'tokens':>6s} {'acc':>6s} {'kv_mb':>6s} {'latency_ms':>10s}")  # 打印表头
    for method in ("uniform", "keyframe", "spatial_pool", "temporal_pool", "perceiver"):  # 遍历压缩方法
        for budget in BUDGETS:  # 遍历 token 预算
            torch.manual_seed(1)  # 每个配置相同初始化种子
            model = VideoQAModel(method, budget).to(device)  # 实例化模型
            train_qa(model, train)  # 训练
            acc = accuracy(model, test)  # 测试准确率
            latency = latency_ms(model, test)  # 每视频延迟
            print(f"{method:13s} {budget:6d} {acc:6.4f} {kv_cache_mb(budget):6.2f} {latency:10.3f}")  # 打印一行结果

    train_long = tuple(tensor.to(device) for tensor in make_qa_dataset(512, 303, num_frames=T_LONG))  # 64 帧训练 QA
    test_long = tuple(tensor.to(device) for tensor in make_qa_dataset(256, 404, num_frames=T_LONG))  # 64 帧测试 QA
    torch.manual_seed(1)  # 固定初始化
    streaming = StreamingQAModel().to(device)  # 流式 memory 模型
    train_qa(streaming, train_long)  # 训练流式模型
    acc = accuracy(streaming, test_long)  # 测试准确率
    latency = latency_ms(streaming, test_long)  # 延迟
    print(f"{'streaming_mem':13s} {MEM_SLOTS:6d} {acc:6.4f} {kv_cache_mb(MEM_SLOTS):6.2f} {latency:10.3f}")  # 打印流式结果
    torch.manual_seed(1)  # 相同初始化
    uniform_long = VideoQAModel("uniform", MEM_SLOTS).to(device)  # 同预算均匀采样基线
    train_qa(uniform_long, train_long)  # 训练
    acc = accuracy(uniform_long, test_long)  # 测试准确率
    latency = latency_ms(uniform_long, test_long)  # 延迟
    print(f"{'uniform_64f':13s} {MEM_SLOTS:6d} {acc:6.4f} {kv_cache_mb(MEM_SLOTS):6.2f} {latency:10.3f}")  # 打印 64 帧均匀采样基线
    print(f"elapsed={time.perf_counter() - start:.2f}s")  # 打印耗时


if __name__ == "__main__":  # 直接运行
    main()  # 启动实验
